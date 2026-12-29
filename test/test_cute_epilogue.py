from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from typing import cast
import unittest
from unittest.mock import patch

import sympy
import torch
from torch.fx import Graph

import helion
from helion._compiler.cute import cute_epilogue
from helion._compiler.cute.epilogue_fanout import _chain_key
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
)
from helion._compiler.device_function import DeviceFunction
from helion._testing import DEVICE
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
import helion.language as hl


def _make_tcgen05_persistent_config(**overrides: object) -> helion.Config:
    defaults: dict[str, object] = {
        "block_sizes": [128, 256, 16],
        "l2_groupings": [1],
        "loop_orders": [[0, 1]],
        "num_stages": 2,
        "num_warps": 8,
        "pid_type": "flat",
        "tcgen05_cluster_m": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    defaults.update(overrides)
    return helion.Config(**defaults)  # type: ignore[arg-type]


class TestCuteEpilogue(unittest.TestCase):
    def test_auxiliary_tensor_expr_helpers(self) -> None:
        """Expression helpers preserve structure and explicit leaf bindings."""
        graph = Graph()
        load_a = cute_epilogue._AuxiliaryTensorLoadExpr(
            load_node=graph.placeholder("load_a"),
            broadcast_axis=None,
            template="{aux}",
        )
        load_b = cute_epilogue._AuxiliaryTensorLoadExpr(
            load_node=graph.placeholder("load_b"),
            broadcast_axis=1,
            template="{aux}",
        )
        aux_product = cute_epilogue._BinaryTensorExpr(
            op_name="mul",
            op_template="{lhs} * {rhs}",
            lhs=load_a,
            rhs=load_b,
        )
        expr = cute_epilogue._BinaryTensorExpr(
            op_name="mul",
            op_template="{lhs} * {rhs}",
            lhs=cute_epilogue._CurrentTensorExpr(),
            rhs=aux_product,
        )
        step = cute_epilogue._AuxiliaryTensorExprStep(expr=expr)

        self.assertEqual(
            cute_epilogue._auxiliary_tensor_expr_operands(expr),
            (load_a, load_b),
        )
        self.assertFalse(cute_epilogue._tensor_expr_contains_current(aux_product))
        self.assertTrue(cute_epilogue._tensor_expr_contains_current(expr))
        self.assertIs(step.hoistable_aux_expr, aux_product)

        # Reverse insertion order demonstrates that rendering looks up each
        # exact leaf instead of consuming locals positionally.
        prelude, result = step.render_hoistable_aux_prelude_and_expr(
            {load_b: "local_b", load_a: "local_a"},
            lambda prefix: prefix,
            "    ",
        )
        self.assertEqual(
            prelude,
            "    tcgen05_aux_product = local_a * local_b\n",
        )
        self.assertEqual(result, "tcgen05_aux_product")
        self.assertEqual(
            step.render_with_hoisted_aux("acc", result),
            "acc * tcgen05_aux_product",
        )

        direct_load_step = cute_epilogue._AuxiliaryTensorExprStep(
            expr=cute_epilogue._BinaryTensorExpr(
                op_name="add",
                op_template="{lhs} + {rhs}",
                lhs=cute_epilogue._CurrentTensorExpr(),
                rhs=load_a,
            )
        )
        self.assertIsNone(direct_load_step.hoistable_aux_expr)

    def test_runtime_scalar_expr_helpers(self) -> None:
        """Scalar leaves render inline and never count as aux loads."""
        graph = Graph()
        load = cute_epilogue._AuxiliaryTensorLoadExpr(
            load_node=graph.placeholder("load"),
            broadcast_axis=None,
            template="{aux}",
        )
        alpha = cute_epilogue._RuntimeScalarExpr(sympy.Symbol("alpha"))
        scale_node = graph.placeholder("scale")
        scale = cute_epilogue._RuntimeScalarExpr(scale_node)
        self.assertTrue(alpha.is_host_scalar)
        self.assertFalse(scale.is_host_scalar)
        scaled_load = cute_epilogue._BinaryTensorExpr(
            op_name="mul",
            op_template="{lhs} * {rhs}",
            lhs=load,
            rhs=scale,
        )
        step = cute_epilogue._AuxiliaryTensorExprStep(
            expr=cute_epilogue._BinaryTensorExpr(
                op_name="add",
                op_template="{lhs} + {rhs}",
                lhs=cute_epilogue._CurrentTensorExpr(),
                rhs=scaled_load,
            )
        )
        chain = cute_epilogue.Tcgen05UnaryEpilogueChain(
            steps=(
                cute_epilogue._AuxiliaryTensorExprStep(
                    expr=cute_epilogue._BinaryTensorExpr(
                        op_name="mul",
                        op_template="{lhs} * {rhs}",
                        lhs=cute_epilogue._CurrentTensorExpr(),
                        rhs=alpha,
                    )
                ),
                step,
            )
        )

        self.assertEqual(step.operands, (load,))
        self.assertEqual(chain.auxiliary_tensor_loads, (load,))
        self.assertEqual(chain.runtime_scalars, (alpha, scale))
        self.assertFalse(cute_epilogue._tensor_expr_contains_current(scaled_load))
        # Both scalar-only sides hoist like any other aux-only expression.
        self.assertIs(chain.steps[0].hoistable_aux_expr, alpha)
        self.assertIs(step.hoistable_aux_expr, scaled_load)
        # Rank-0 loads key by node identity; host scalars by expression.
        self.assertEqual(
            _chain_key(chain),
            _chain_key(
                cute_epilogue.Tcgen05UnaryEpilogueChain(
                    steps=(
                        cute_epilogue._AuxiliaryTensorExprStep(
                            expr=cute_epilogue._BinaryTensorExpr(
                                op_name="mul",
                                op_template="{lhs} * {rhs}",
                                lhs=cute_epilogue._CurrentTensorExpr(),
                                rhs=cute_epilogue._RuntimeScalarExpr(
                                    sympy.Symbol("alpha")
                                ),
                            )
                        ),
                        step,
                    )
                )
            ),
        )
        self.assertNotEqual(
            _chain_key(chain),
            _chain_key(
                cute_epilogue.Tcgen05UnaryEpilogueChain(
                    steps=(
                        chain.steps[0],
                        cute_epilogue._AuxiliaryTensorExprStep(
                            expr=cute_epilogue._BinaryTensorExpr(
                                op_name="add",
                                op_template="{lhs} + {rhs}",
                                lhs=cute_epilogue._CurrentTensorExpr(),
                                rhs=cute_epilogue._BinaryTensorExpr(
                                    op_name="mul",
                                    op_template="{lhs} * {rhs}",
                                    lhs=load,
                                    rhs=cute_epilogue._RuntimeScalarExpr(
                                        graph.placeholder("other_scale")
                                    ),
                                ),
                            )
                        ),
                    )
                )
            ),
        )

        # Rendering reads the current device function: a host scalar renders
        # its sympy expression, a rank-0 load its pinned base-pointer read.
        scale_tensor_node = graph.placeholder("scale_tensor")
        scale_tensor_node.meta["val"] = torch.empty((), dtype=torch.float32)
        scale_node.args = (scale_tensor_node,)
        device_function = SimpleNamespace(
            sympy_expr=str,
            tensor_arg=lambda tensor: SimpleNamespace(name="scale"),
            placeholder_args=set(),
        )
        with patch.object(DeviceFunction, "current", lambda: device_function):
            prelude, result = chain.render_prelude_and_expr(
                "acc",
                lambda prefix: prefix,
                "    ",
                aux_locals_by_expr={load: "aux_0"},
            )
        self.assertEqual(
            prelude,
            "    tcgen05_chain_step = acc * cutlass.Float32(alpha)\n"
            "    tcgen05_aux_product = aux_0 * cutlass.Float32((scale.iterator).load())\n"
            "    tcgen05_chain_step = tcgen05_chain_step + tcgen05_aux_product\n",
        )
        self.assertEqual(result, "tcgen05_chain_step")
        self.assertEqual(device_function.placeholder_args, {"scale"})

    def test_auxiliary_tensor_expr_fx_helpers(self) -> None:
        """The structural precheck and metadata-aware classifier stay distinct."""
        graph = Graph()
        load_a = graph.placeholder("load_a")
        load_a.meta["val"] = torch.empty((4, 4), dtype=torch.float32)
        load_b = graph.placeholder("load_b")
        load_b.meta["val"] = torch.empty((4, 4), dtype=torch.float32)
        product = graph.call_function(
            torch.ops.aten.mul.Tensor,
            args=(load_a, load_b),
        )
        product.meta["val"] = torch.empty((4, 4), dtype=torch.float32)
        relu = graph.call_function(torch.ops.aten.relu.default, args=(product,))
        relu.meta["val"] = torch.empty((4, 4), dtype=torch.float32)
        unsupported = graph.call_function(torch.ops.aten.sum.default, args=(load_a,))
        unsupported.meta["val"] = torch.empty((), dtype=torch.float32)

        with patch.object(
            cute_epilogue,
            "_is_helion_load_node",
            side_effect=lambda node: node is load_a or node is load_b,
        ):
            self.assertTrue(cute_epilogue._is_auxiliary_tensor_expr_node(relu))
            self.assertFalse(cute_epilogue._is_auxiliary_tensor_expr_node(unsupported))

        def load_kind(
            node: torch.fx.Node,
            **kwargs: object,
        ) -> tuple[str, int | None] | None:
            if node is load_a:
                return "exact", None
            if node is load_b:
                return "broadcast", 1
            return None

        with patch.object(
            cute_epilogue,
            "aux_tensor_load_kind",
            side_effect=load_kind,
        ):
            classified = cute_epilogue._classify_auxiliary_tensor_expr(
                product,
                carrier_tile_shape=(4, 4),
                carrier_tile_index_nodes=None,
                carrier_global_shape=(4, 4),
            )
            self.assertIsNone(
                cute_epilogue._classify_auxiliary_tensor_expr(
                    unsupported,
                    carrier_tile_shape=(4, 4),
                    carrier_tile_index_nodes=None,
                    carrier_global_shape=(4, 4),
                )
            )

        self.assertIsInstance(classified, cute_epilogue._BinaryTensorExpr)
        assert isinstance(classified, cute_epilogue._BinaryTensorExpr)
        self.assertIsInstance(classified.lhs, cute_epilogue._AuxiliaryTensorLoadExpr)
        self.assertIsInstance(classified.rhs, cute_epilogue._AuxiliaryTensorLoadExpr)
        assert isinstance(classified.lhs, cute_epilogue._AuxiliaryTensorLoadExpr)
        assert isinstance(classified.rhs, cute_epilogue._AuxiliaryTensorLoadExpr)
        self.assertIs(classified.lhs.load_node, load_a)
        self.assertIsNone(classified.lhs.broadcast_axis)
        self.assertIs(classified.rhs.load_node, load_b)
        self.assertEqual(classified.rhs.broadcast_axis, 1)

    def test_auxiliary_tensor_expr_helpers_reject_unknown_variant(self) -> None:
        """Every recursive expression helper fails loudly on a new variant."""
        unknown = cast("Any", object())
        for helper in (
            cute_epilogue._auxiliary_tensor_expr_operands,
            cute_epilogue._tensor_expr_contains_current,
        ):
            with (
                self.subTest(helper=helper.__name__),
                self.assertRaisesRegex(
                    AssertionError, "unexpected tensor expression: object"
                ),
            ):
                helper(unknown)
        with self.assertRaisesRegex(
            AssertionError, "unexpected tensor expression: object"
        ):
            cute_epilogue._render_auxiliary_tensor_expr(
                unknown,
                "acc",
                {},
                lambda prefix: prefix,
                "",
            )

    @onlyBackends(["cute"])
    def test_tcgen05_fused_auxiliary_product_codegen(self) -> None:
        """An explicitly grouped pair of scale loads stays one epilogue step."""

        @helion.kernel(backend="cute", static_shapes=True)
        def scaled_fp8(
            x: torch.Tensor,
            y: torch.Tensor,
            scale_m: torch.Tensor,
            scale_n: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                tile_scale = scale_m[tile_m, tile_n] * scale_n[tile_n]
                out[tile_m, tile_n] = (acc * tile_scale).to(torch.bfloat16)
            return out

        args = (
            torch.empty([256, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([128, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([256, 1], device=DEVICE).expand(256, 128),
            torch.empty([128], device=DEVICE),
        )
        cfg = _make_tcgen05_persistent_config(
            block_sizes=[128, 128, 128],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            indexing=["tensor_descriptor"] * 5,
        )
        with patch_cute_mma_support():
            bound = scaled_fp8.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            code = bound.to_code(cfg)

        loop_pos = code.index("for _tcgen05_subtile in cutlass.range")
        product_pos = code.index(
            "tcgen05_aux_loaded_0 * tcgen05_aux_loaded_1", loop_pos
        )
        acc_pos = code.index("tcgen05_acc_loaded", loop_pos)
        self.assertLess(product_pos, acc_pos)

    @onlyBackends(["cute"])
    def test_tcgen05_fused_reused_auxiliary_load_codegen(self) -> None:
        """Two steps reading one FX load share its leaf: one load, one local."""

        @helion.kernel(backend="cute", static_shapes=True)
        def scaled_fp8(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                tile_scale = scale[tile_m, tile_n]
                acc = acc + tile_scale
                out[tile_m, tile_n] = (acc + tile_scale).to(torch.bfloat16)
            return out

        args = (
            torch.empty([256, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([128, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([256, 1], device=DEVICE).expand(256, 128),
        )
        cfg = _make_tcgen05_persistent_config(
            block_sizes=[128, 128, 128],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            indexing=["tensor_descriptor"] * 4,
        )
        with patch_cute_mma_support():
            bound = scaled_fp8.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            code = bound.to_code(cfg)

        loop_pos = code.index("for _tcgen05_subtile in cutlass.range")
        chain_lines = [
            line
            for line in code[loop_pos:].splitlines()
            if "tcgen05_chain_step" in line and " = " in line
        ]
        self.assertGreaterEqual(len(chain_lines), 2)
        self.assertIn("tcgen05_aux_loaded_0", chain_lines[0])
        self.assertIn("tcgen05_aux_loaded_0", chain_lines[1])
        self.assertNotIn("tcgen05_aux_loaded_1", code)

    @onlyBackends(["cute"])
    def test_tcgen05_fused_auxiliary_unary_expr_codegen(self) -> None:
        """Whitelisted unary ops can consume a grouped auxiliary expression."""

        @helion.kernel(backend="cute", static_shapes=True)
        def scaled_fp8(
            x: torch.Tensor,
            y: torch.Tensor,
            scale_m: torch.Tensor,
            scale_n: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                tile_scale = torch.exp(scale_m[tile_m, tile_n] * scale_n[tile_n])
                out[tile_m, tile_n] = (tile_scale - acc).to(torch.bfloat16)
            return out

        args = (
            torch.empty([256, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([128, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([256, 1], device=DEVICE).expand(256, 128),
            torch.empty([128], device=DEVICE),
        )
        cfg = _make_tcgen05_persistent_config(
            block_sizes=[128, 128, 128],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            indexing=["tensor_descriptor"] * 5,
        )
        with patch_cute_mma_support():
            bound = scaled_fp8.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            code = bound.to_code(cfg)

        loop_pos = code.index("for _tcgen05_subtile in cutlass.range")
        product_pos = code.index(
            "tcgen05_aux_loaded_0 * tcgen05_aux_loaded_1", loop_pos
        )
        unary_pos = code.index("_cute_exp_exact_f32x2(tcgen05_aux_product", product_pos)
        acc_pos = code.index("tcgen05_acc_loaded", loop_pos)
        carrier_line = next(
            line
            for line in code[acc_pos:].splitlines()
            if "tcgen05_chain_step" in line and " = " in line
        )
        self.assertLess(product_pos, unary_pos)
        self.assertLess(unary_pos, acc_pos)
        self.assertIn("tcgen05_acc_loaded", carrier_line)
        self.assertIn("tcgen05_aux_expr", carrier_line)
        self.assertIn(" - ", carrier_line)
        self.assertLess(
            carrier_line.index("tcgen05_aux_expr"),
            carrier_line.index("tcgen05_acc_loaded"),
        )

        int_args = (
            args[0],
            args[1],
            torch.empty([256, 1], device=DEVICE, dtype=torch.int32).expand(256, 128),
            torch.empty([128], device=DEVICE, dtype=torch.int32),
        )
        with patch_cute_mma_support():
            int_bound = scaled_fp8.bind(int_args)
            int_bound.env.config_spec.tcgen05.search_enabled = True
            int_code = int_bound.to_code(cfg)
        # Integers multiply before they convert, so the product wraps as in torch.
        self.assertRegex(
            int_code,
            r"(\w+) = tcgen05_aux_loaded_0 \* tcgen05_aux_loaded_1\n"
            r"\s*(\w+) = \1\.to\(cutlass\.Float32\)\n"
            r"\s*\w+ = cute\.math\.exp\(\2\)\n",
        )

        @helion.kernel(backend="cute", static_shapes=True)
        def integer_scaled(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = (acc + scale[tile_m, tile_n] * 2).to(
                    torch.bfloat16
                )
            return out

        int_scalar_cfg = _make_tcgen05_persistent_config(
            block_sizes=[128, 128, 128],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            indexing=["tensor_descriptor"] * 4,
        )
        with patch_cute_mma_support():
            int_scalar_bound = integer_scaled.bind((args[0], args[1], int_args[2]))
            int_scalar_bound.env.config_spec.tcgen05.search_enabled = True
            int_scalar_code = int_scalar_bound.to_code(int_scalar_cfg)
        self.assertRegex(
            int_scalar_code,
            r"(\w+) = tcgen05_aux_loaded_0 \* cutlass\.Int32\(2\)\n"
            r"\s*\w+ = \1\.to\(cutlass\.Float32\)\n",
        )

    @onlyBackends(["cute"])
    def test_tcgen05_bm256_broadcast_scales_reuse_auxiliary_loads(self) -> None:
        """The four-CTA full-tile epilogue reuses both broadcast scales."""

        @helion.kernel(backend="cute", static_shapes=True)
        def scaled_fp8(
            x: torch.Tensor,
            y: torch.Tensor,
            scale_m: torch.Tensor,
            scale_n: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                tile_scale = scale_m[tile_m, tile_n] * scale_n[tile_n]
                out[tile_m, tile_n] = (acc * tile_scale).to(torch.bfloat16)
            return out

        args = (
            torch.empty([512, 128], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([128, 256], device=DEVICE, dtype=torch.float8_e4m3fn),
            torch.empty([512, 1], device=DEVICE).expand(512, 256),
            torch.empty([256], device=DEVICE),
        )
        cfg = _make_tcgen05_persistent_config(
            block_sizes=[256, 128, 128],
            pid_type="persistent_blocked",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_acc_stages=1,
            tcgen05_aux_load_placement=TCGEN05_AUX_LOAD_PLACEMENT_PRE_ACC_WAIT,
            indexing=["tensor_descriptor"] * 5,
        )
        with patch_cute_mma_support():
            bound = scaled_fp8.bind(args)
            bound.env.config_spec.tcgen05.search_enabled = True
            code = bound.to_code(cfg)

        self.assertIn(
            "tcgen05_aux_rowvec_smem_layout_1 = "
            "cute.make_layout((4, 128), stride=(128, 1))",
            code,
        )
        self.assertIn(
            "tcgen05_aux_rowvec_tiled_copy_1 = cute.make_tiled_copy_tv",
            code,
        )
        self.assertIn(
            "tcgen05_aux_rowvec_thr_copy_1 = "
            "tcgen05_aux_rowvec_tiled_copy_1.get_slice("
            "tcgen05_epi_tidx % cutlass.Int32(32))",
            code,
        )
        self.assertIn(
            "tcgen05_aux_rowvec_smem_1[tcgen05_epi_tidx // "
            "cutlass.Int32(32), None].iterator",
            code,
        )
        scalar_hoist = (
            "tcgen05_colvec_scalar_full_0 = tcgen05_tTR_gAux_grouped_0[0, 0, 0, 0]"
        )
        self.assertIn(scalar_hoist, code)
        scalar_read = "tcgen05_aux_loaded_0 = tcgen05_colvec_scalar_full_0"
        self.assertIn(scalar_read, code)
        self.assertNotIn(
            "tcgen05_aux_loaded_0 = tcgen05_tTR_gAux_grouped_0.load()", code
        )
        loop_pos = code.index("for _tcgen05_subtile in cutlass.range")
        self.assertLess(code.index(scalar_hoist), loop_pos)
        scalar_use_pos = code.index(scalar_read, loop_pos)
        product_pos = code.index("tcgen05_aux_product", scalar_use_pos)
        wait_pos = code.index("tcgen05_acc_pipeline.consumer_wait", loop_pos)
        self.assertLess(scalar_use_pos, product_pos)
        self.assertLess(product_pos, wait_pos)
        self.assertNotIn("tcgen05_aux_rowvec_pred_1", code)

    @onlyBackends(["cute"])
    def test_tcgen05_packed_f32x2_helpers_match_pointwise_bit_exact(self) -> None:
        """GPU bit-exact check (``.view(torch.int32)``, ``rtol=0, atol=0``) of
        all packed f32x2 epilogue helpers (``tanh``, ``gelu_erf``,
        ``gelu_tanh``, ``silu``, ``exp``, ``log1p``, plus ``softplus`` and
        ``mish``) against the pointwise CuTe lowering (asserting both the
        spliced tcgen05 helper call and that the ``gelu`` reference uses
        libdevice ``cute.math.erf`` rather than ``_cute_gelu_erf_exact_f32x2``)."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        def mm_helpers(
            x: torch.Tensor,
            eye: torch.Tensor,
            aux: torch.Tensor,
            op: hl.constexpr,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = eye.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], eye[tk, tn])
                # ``acc`` is +0.0, so ``-acc`` is -0.0 and ``(-0.0) + aux`` is
                # bit-identical to ``aux`` for every IEEE float (+0.0, -0.0,
                # subnormals, +-inf, NaN).
                v = (-acc) + aux[tm, tn]
                if op == "tanh":
                    out[tm, tn] = torch.tanh(v)
                elif op == "gelu":
                    out[tm, tn] = torch.nn.functional.gelu(v)
                elif op == "gelu_tanh":
                    out[tm, tn] = torch.nn.functional.gelu(v, approximate="tanh")
                elif op == "silu":
                    out[tm, tn] = torch.nn.functional.silu(v)
                elif op == "exp":
                    out[tm, tn] = torch.exp(v)
                elif op == "log1p":
                    out[tm, tn] = torch.log1p(v)
                elif op == "softplus":
                    out[tm, tn] = torch.nn.functional.softplus(v)
                elif op == "mish":
                    out[tm, tn] = torch.nn.functional.mish(v)
            return out

        def pw_helpers(x: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                v = x[tile]
                if op == "tanh":
                    out[tile] = torch.tanh(v)
                elif op == "gelu":
                    # Lower via libdevice ``cute.math.erf`` (not
                    # ``_cute_gelu_erf_exact_f32x2``) so the packed erf
                    # polynomial is checked against libdevice, not itself.
                    out[tile] = 0.5 * v * (1.0 + torch.erf(v * 0.7071067811865476))
                elif op == "gelu_tanh":
                    out[tile] = torch.nn.functional.gelu(v, approximate="tanh")
                elif op == "silu":
                    out[tile] = torch.nn.functional.silu(v)
                elif op == "exp":
                    out[tile] = torch.exp(v)
                elif op == "log1p":
                    out[tile] = torch.log1p(v)
                elif op == "softplus":
                    out[tile] = torch.nn.functional.softplus(v)
                elif op == "mish":
                    out[tile] = torch.nn.functional.mish(v)
            return out

        special = torch.tensor(
            [
                float("nan"),
                float("-inf"),
                float("inf"),
                -0.0,
                0.0,
                2.0**-148,
                -(2.0**-148),
                2.0**-126,
                2.0**-125,
                -1.0,
                -1.5,
                -0.9999,
                -10.0,
                -5.2,
                0.6,
                -0.6,
                9.010914,
                -9.010914,
                1.0037584,
                -1.0037584,
                20.0,
                20.1,
                -88.0,
                -87.5,
                -90.0,
                88.0,
                1.0,
            ],
            dtype=torch.float32,
        )
        dense = torch.linspace(-110.0, 40.0, 128 * 64 - special.numel())
        aux = torch.cat([special, dense]).reshape(128, 64).to(device=DEVICE)
        zeros_x = torch.zeros((128, 32), dtype=torch.bfloat16, device=DEVICE)
        zeros_y = torch.zeros((32, 64), dtype=torch.bfloat16, device=DEVICE)
        cfg = helion.Config(
            block_sizes=[128, 64, 32],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        cases: list[tuple[str, bool, tuple[str, ...]]] = [
            ("tanh", False, ("_cute_tanh_exact_f32x2(",)),
            ("gelu", False, ("_cute_gelu_erf_exact_f32x2(",)),
            ("gelu_tanh", False, ("_cute_gelu_tanh_exact_f32x2(",)),
            ("gelu_tanh", True, ("_cute_gelu_tanh_exact_f32x2(", "fastmath=True")),
            ("silu", False, ("_cute_silu_exact_f32x2(",)),
            ("exp", False, ("_cute_exp_exact_f32x2(",)),
            ("log1p", False, ("_cute_log1p_exact_f32x2(",)),
            ("softplus", False, ("_cute_exp_exact_f32x2(", "_cute_log1p_exact_f32x2(")),
            (
                "mish",
                False,
                (
                    "_cute_exp_exact_f32x2(",
                    "_cute_log1p_exact_f32x2(",
                    "_cute_tanh_exact_f32x2(",
                ),
            ),
        ]
        pw_cfg = helion.Config(block_sizes=[256])
        for op, fast_math, expected_markers in cases:
            with self.subTest(op=op, fast_math=fast_math):
                bound = helion.kernel(
                    mm_helpers, backend="cute", static_shapes=True, fast_math=fast_math
                ).bind((zeros_x, zeros_y, aux, op))
                bound.env.config_spec.tcgen05.search_enabled = True
                fused_src = bound.to_code(cfg)
                chain_lines = [
                    line
                    for line in fused_src.splitlines()
                    if "tcgen05_chain_step_" in line
                ]
                self.assertTrue(chain_lines, f"{op}: expected spliced tcgen05 chain")
                chain_block = "\n".join(chain_lines)
                for marker in expected_markers:
                    self.assertIn(marker, chain_block)
                bound.set_config(cfg)
                fused_out = bound(zeros_x, zeros_y, aux, op).flatten()
                pw_bound = helion.kernel(
                    pw_helpers,
                    backend="cute",
                    static_shapes=True,
                    fast_math=fast_math,
                ).bind((aux.flatten(), op))
                if op == "gelu":
                    pw_src = pw_bound.to_code(pw_cfg)
                    self.assertIn("cute.math.erf(", pw_src)
                    self.assertNotIn("_cute_gelu_erf_exact_f32x2(", pw_src)
                pw_bound.set_config(pw_cfg)
                unfused_out = pw_bound(aux.flatten(), op)
                # Compare NaN mask + exact int32 bits (including signed zero).
                self.assertTrue(
                    torch.equal(torch.isnan(fused_out), torch.isnan(unfused_out))
                )
                non_nan = ~torch.isnan(unfused_out)
                torch.testing.assert_close(
                    fused_out[non_nan].view(torch.int32),
                    unfused_out[non_nan].view(torch.int32),
                    rtol=0,
                    atol=0,
                )

    @onlyBackends(["cute"])
    def test_tcgen05_multistep_rowvec_stage_runtime(self) -> None:
        """GPU runtime check of multi-step promoted FP32 rowvec SMEM staging
        (``bn=256``, ``bias + tanh`` on ``pre_acc_wait``)."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_bias_tanh(
            a_t: torch.Tensor, w_t: torch.Tensor, bias_t: torch.Tensor
        ) -> torch.Tensor:
            m_d, k_d = a_t.size()
            _, n_d = w_t.size()
            out_t = torch.empty([m_d, n_d], dtype=a_t.dtype, device=a_t.device)
            for tm, tn in hl.tile([m_d, n_d]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_d):
                    acc = torch.addmm(acc, a_t[tm, tk], w_t[tk, tn])
                out_t[tm, tn] = torch.tanh(acc + bias_t[tn].to(torch.float32)).to(
                    a_t.dtype
                )
            return out_t

        a256 = torch.randn((256, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w256 = torch.randn((128, 256), device=DEVICE, dtype=torch.bfloat16) * 0.25
        b256 = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16) * 0.25
        bound_256 = mm_bias_tanh.bind((a256, w256, b256))
        bound_256.env.config_spec.tcgen05.search_enabled = True
        cfg_256 = helion.Config(
            block_sizes=[256, 256, 64],
            pid_type="persistent_blocked",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        src_256 = bound_256.to_code(cfg_256)
        self.assertIn("tcgen05_aux_rowvec_smem_layout_0", src_256)
        self.assertIn("_cute_tanh_exact_f32x2(", src_256)
        bound_256.set_config(cfg_256)
        out_256 = bound_256(a256, w256, b256)
        expected_256 = torch.tanh(a256.float() @ w256.float() + b256.float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(out_256, expected_256, rtol=1e-2, atol=2e-2)

    @onlyBackends(["cute"])
    def test_tcgen05_heavy_epilogue_rolled_and_rowvec_hoist_runtime(self) -> None:
        """GPU runtime check for rolled heavy epilogues (``unroll=1``) and
        cooperatively hoisted pure 1D row-vector subexpressions."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_bias_exp_tanh(
            x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = torch.exp(acc + b[tn].to(torch.float32))
                out[tm, tn] = torch.tanh(v).to(x.dtype)
            return out

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_live_bn_sqrt(
            x: torch.Tensor,
            w: torch.Tensor,
            mean: torch.Tensor,
            var: torch.Tensor,
            g: torch.Tensor,
            b: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
                invstd = torch.sqrt(var[tn].to(torch.float32) + eps)
                t = (acc - mean[tn].to(torch.float32)) * invstd * g[tn].to(
                    torch.float32
                ) + b[tn].to(torch.float32)
                out[tm, tn] = torch.relu(t).to(x.dtype)
            return out

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_two_leaf_rv(
            x: torch.Tensor, w: torch.Tensor, a: torch.Tensor, b: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
                out[tm, tn] = (
                    acc * (a[tn].to(torch.float32) * b[tn].to(torch.float32))
                ).to(x.dtype)
            return out

        cfg = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        gen = torch.Generator(device=DEVICE).manual_seed(7)

        # 1. Heavy multi-transcendental chain runs with rolled subtile loop.
        x = (
            torch.randn((512, 128), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        wt = (
            torch.randn((128, 256), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        b = torch.randn((256,), generator=gen, device=DEVICE).to(torch.bfloat16) * 0.1
        b_heavy = mm_bias_exp_tanh.bind((x, wt, b))
        b_heavy.env.config_spec.tcgen05.search_enabled = True
        src_heavy = b_heavy.to_code(cfg)
        self.assertIn(
            "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):",
            src_heavy,
        )
        b_heavy.set_config(cfg)
        got_heavy = b_heavy(x, wt, b)
        ref_heavy = torch.tanh(torch.exp(x.float() @ wt.float() + b.float())).to(
            torch.bfloat16
        )
        torch.testing.assert_close(got_heavy, ref_heavy, rtol=2e-2, atol=2e-2)

        # 2. Live BN sqrt hoisted subexpr on full N=256 and partial N=192 (bn=128).
        for n_val in (256, 192):
            with self.subTest(live_bn_n=n_val):
                xn = (
                    torch.randn((512, 128), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.25
                )
                wn = (
                    torch.randn((128, n_val), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.25
                )
                mean = (
                    torch.randn((n_val,), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.1
                )
                var = (torch.rand((n_val,), generator=gen, device=DEVICE) + 0.5).to(
                    torch.bfloat16
                )
                g = (torch.rand((n_val,), generator=gen, device=DEVICE) + 0.5).to(
                    torch.bfloat16
                )
                bias = (
                    torch.randn((n_val,), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.1
                )
                cfg_bn = helion.Config(
                    block_sizes=[256, 128, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cta_group="two",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=4,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                    tcgen05_aux_load_placement="post_acc_wait",
                )
                b_bn = mm_live_bn_sqrt.bind((xn, wn, mean, var, g, bias, 1e-5))
                b_bn.env.config_spec.tcgen05.search_enabled = True
                src_bn = b_bn.to_code(cfg_bn)
                self.assertIn("tcgen05_hoisted_rv_smem_0", src_bn)
                b_bn.set_config(cfg_bn)
                got_bn = b_bn(xn, wn, mean, var, g, bias, 1e-5)
                scale_ref = torch.sqrt(var.float() + 1e-5)
                ref_bn = torch.relu(
                    (xn.float() @ wn.float() - mean.float()) * scale_ref * g.float()
                    + bias.float()
                ).to(torch.bfloat16)
                torch.testing.assert_close(got_bn, ref_bn, rtol=2e-2, atol=2e-2)

        # 3. Multi-leaf pure-rowvec subexpression (a[tn] * b[tn]).
        a = (torch.rand((256,), generator=gen, device=DEVICE) + 0.5).to(torch.bfloat16)
        b2_vec = (torch.rand((256,), generator=gen, device=DEVICE) + 0.5).to(
            torch.bfloat16
        )
        b_two = mm_two_leaf_rv.bind((x, wt, a, b2_vec))
        b_two.env.config_spec.tcgen05.search_enabled = True
        src_two = b_two.to_code(cfg)
        self.assertIn("tcgen05_hoisted_rv_smem_0", src_two)
        b_two.set_config(cfg)
        got_two = b_two(x, wt, a, b2_vec)
        ref_two = ((x.float() @ wt.float()) * (a.float() * b2_vec.float())).to(
            torch.bfloat16
        )
        torch.testing.assert_close(got_two, ref_two, rtol=2e-2, atol=2e-2)

    @onlyBackends(["cute"])
    def test_tcgen05_small_k_two_cta_single_tile_and_colvec_runtime(self) -> None:
        """GPU runtime check for 2-CTA single-K-tile TMA tails (K=40 < bk=64),
        small-K K=16 seeds, and 16-bit colvec (sc, sr) paired schedules."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_folded(
            x: torch.Tensor, w: torch.Tensor, sc: torch.Tensor, sh: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
                out[tm, tn] = torch.relu(acc * sc[tn] + sh[tn]).to(x.dtype)
            return out

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_sc_sr(
            x: torch.Tensor, wt: torch.Tensor, sc: torch.Tensor, sr_col: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                out[tm, tn] = (acc * sc[tn] * sr_col[tm, tn]).to(x.dtype)
            return out

        gen = torch.Generator(device=DEVICE).manual_seed(11)

        # 1. K=40 < bk=64 on 2-CTA [256, 64, 64] (both N-edge N=240 and full N=128).
        for m_val, n_val in ((4096, 240), (8192, 128)):
            with self.subTest(k40_n=n_val):
                x = (
                    torch.randn((m_val, 40), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.25
                )
                w = (
                    torch.randn((40, n_val), generator=gen, device=DEVICE).to(
                        torch.bfloat16
                    )
                    * 0.25
                )
                sc = torch.rand((n_val,), generator=gen, device=DEVICE) + 0.5
                sh = torch.randn((n_val,), generator=gen, device=DEVICE) * 0.1
                b = mm_folded.bind((x, w, sc, sh))
                b.env.config_spec.tcgen05.search_enabled = True
                two_cta = next(
                    s
                    for s in b.config_spec.autotune_seed_configs()
                    if s.config["block_sizes"] == [256, 64, 64]
                    and s.config.get("tcgen05_cluster_m") == 2
                )
                b.set_config(two_cta)
                got = b(x, w, sc, sh)
                ref = torch.relu(x.float() @ w.float() * sc + sh).to(torch.bfloat16)
                torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

        # 2. K=16 on seeded flat [128, 32, 16].
        x16 = (
            torch.randn((256, 16), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        w16 = (
            torch.randn((16, 96), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        sc16 = torch.rand((96,), generator=gen, device=DEVICE) + 0.5
        sh16 = torch.randn((96,), generator=gen, device=DEVICE) * 0.1
        b16 = mm_folded.bind((x16, w16, sc16, sh16))
        b16.env.config_spec.tcgen05.search_enabled = True
        flat16 = next(
            s
            for s in b16.config_spec.autotune_seed_configs()
            if s.config["block_sizes"] == [128, 32, 16]
            and s.config["pid_type"] == "flat"
        )
        b16.set_config(flat16)
        got16 = b16(x16, w16, sc16, sh16)
        ref16 = torch.relu(x16.float() @ w16.float() * sc16 + sh16).to(torch.bfloat16)
        torch.testing.assert_close(got16, ref16, rtol=2e-2, atol=2e-2)

        # 3. 16-bit colvec (sc, sr) on seeded 2x2 paired config.
        xc = (
            torch.randn((512, 128), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        wc = (
            torch.randn((128, 512), generator=gen, device=DEVICE).to(torch.bfloat16)
            * 0.25
        )
        scc = torch.rand((512,), generator=gen, device=DEVICE) + 0.5
        src = torch.rand((512,), generator=gen, device=DEVICE) + 0.5
        sr_col = src[:, None].expand(512, 512)
        bc = mm_sc_sr.bind((xc, wc, scc, sr_col))
        bc.env.config_spec.tcgen05.search_enabled = True
        cfg_c = next(
            s
            for s in bc.config_spec.autotune_seed_configs()
            if s.config["block_sizes"] == [256, 256, 64]
            and s.config.get("tcgen05_cluster_n") == 2
        )
        bc.set_config(cfg_c)
        got_c = bc(xc, wc, scc, sr_col)
        ref_c = (xc.float() @ wc.float() * scc * src[:, None]).to(torch.bfloat16)
        torch.testing.assert_close(got_c, ref_c, rtol=2e-2, atol=2e-2)

    @onlyBackends(["cute"])
    def test_tcgen05_row_scatter_runtime(self) -> None:
        """GPU runtime check of tcgen05 row-scatter sinks (``atomic_add`` and
        indirect row store) across all three TMEM ownership layouts (``thread``,
        ``warp_pair``, ``lanes``), ``int32``/``int64`` indices, epilogue chains,
        and odd/partial N widths."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_index_add(
            x: torch.Tensor,
            w: torch.Tensor,
            idx: torch.Tensor,
            out: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
                hl.atomic_add(out, [idx[tm], tn], torch.relu(acc))
            return out

        @helion.kernel(backend="cute", static_shapes=True)
        def mm_kv_append(
            x: torch.Tensor,
            w: torch.Tensor,
            pos: torch.Tensor,
            cache: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
                cache[pos[tm], tn] = acc.to(cache.dtype)
            return cache

        gen = torch.Generator(device=DEVICE).manual_seed(7)
        # Cover all 3 ownership layouts + vectorized (N=64), v2 (N=50), scalar (N=49):
        add_cases = [
            # warp_pair (bm=128 2-CTA), int64 idx, vectorized red.global.add.v4.f32
            (
                "warp_pair_v4_i64",
                256,
                64,
                128,
                100,
                torch.int64,
                helion.Config(
                    block_sizes=[128, 64, 64],
                    pid_type="persistent_blocked",
                    tcgen05_cta_group="two",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=4,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "_cute_red_add_f32_vec(",
            ),
            # thread (bm=256 2-CTA), int32 idx, partial M=300, v4
            (
                "thread_2cta_v4_i32_edgeM",
                300,
                128,
                128,
                150,
                torch.int32,
                helion.Config(
                    block_sizes=[256, 128, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cta_group="two",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "_cute_red_add_f32_vec(",
            ),
            # thread (bm=128 1-CTA), width-2 vectorized N=50
            (
                "thread_1cta_v2_N50",
                128,
                50,
                64,
                64,
                torch.int64,
                helion.Config(
                    block_sizes=[128, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "_cute_red_add_f32_vec(",
            ),
            # thread (bm=128 1-CTA), odd N=49 scalar fallback
            (
                "thread_1cta_scalar_N49",
                128,
                49,
                64,
                64,
                torch.int64,
                helion.Config(
                    block_sizes=[128, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "cute.arch.atomic_add(",
            ),
            # lanes (bm=64 1-CTA), partial N=48
            (
                "lanes_1cta_N48",
                64,
                48,
                64,
                40,
                torch.int64,
                helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "tcgen05_scat_roff1",
            ),
        ]
        for label, m, n, k, r, idx_dtype, cfg, marker in add_cases:
            with self.subTest(case=label):
                x = (
                    torch.randn((m, k), generator=gen, device=DEVICE).to(torch.bfloat16)
                    * 0.25
                )
                w = (
                    torch.randn((n, k), generator=gen, device=DEVICE).to(torch.bfloat16)
                    * 0.25
                )
                idx = torch.randint(0, r, (m,), generator=gen, device=DEVICE).to(
                    idx_dtype
                )
                out = torch.zeros((r, n), dtype=torch.float32, device=DEVICE)
                bound = mm_index_add.bind((x, w, idx, out))
                bound.env.config_spec.tcgen05.search_enabled = True
                src = bound.to_code(cfg)
                self.assertIn("tcgen05_scat_roff", src)
                self.assertIn(marker, src)
                bound.set_config(cfg)
                bound(x, w, idx, out)
                expected = torch.zeros_like(out)
                expected.index_add_(
                    0, idx.long(), torch.relu(x.float() @ w.t().float())
                )
                torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)

        # Indirect row store (KV-cache append): thread 2-CTA (16B) + lanes 1-CTA.
        kv_cases = [
            (
                "kv_thread_2cta_16B",
                256,
                128,
                128,
                512,
                helion.Config(
                    block_sizes=[256, 128, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cta_group="two",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "AddressSpace.gmem, assumed_align=16",
            ),
            (
                "kv_lanes_1cta",
                64,
                64,
                64,
                256,
                helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_num_epi_warps=4,
                ),
                "tcgen05_scat_roff1",
            ),
        ]
        for label, m, n, k, r, cfg, marker in kv_cases:
            with self.subTest(case=label):
                x = (
                    torch.randn((m, k), generator=gen, device=DEVICE).to(torch.bfloat16)
                    * 0.25
                )
                w = (
                    torch.randn((n, k), generator=gen, device=DEVICE).to(torch.bfloat16)
                    * 0.25
                )
                pos = torch.randperm(r, generator=gen, device=DEVICE)[:m].to(
                    torch.int64
                )
                cache = torch.zeros((r, n), dtype=torch.bfloat16, device=DEVICE)
                bound = mm_kv_append.bind((x, w, pos, cache))
                bound.env.config_spec.tcgen05.search_enabled = True
                src = bound.to_code(cfg)
                self.assertIn("tcgen05_scat_roff", src)
                self.assertIn(marker, src)
                bound.set_config(cfg)
                bound(x, w, pos, cache)
                expected = torch.zeros_like(cache)
                expected.index_copy_(
                    0, pos, (x.float() @ w.t().float()).to(torch.bfloat16)
                )
                torch.testing.assert_close(cache, expected, rtol=2e-2, atol=2e-2)

        # Verify explicit atomic root cast ``acc.to(bf16)`` into fp32 ``out``
        # is preserved (1.00390625 rounds to 1.0 in bf16, not 1.00390625).
        @helion.kernel(backend="cute", static_shapes=True)
        def mm_index_add_bf16_cast(
            x: torch.Tensor,
            w: torch.Tensor,
            idx: torch.Tensor,
            out: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
                hl.atomic_add(out, [idx[tm], tn], acc.to(torch.bfloat16))
            return out

        x_rc = torch.zeros((128, 64), dtype=torch.bfloat16, device=DEVICE)
        w_rc = torch.zeros((64, 64), dtype=torch.bfloat16, device=DEVICE)
        # 1.0 * 1.0 + 2**-8 * 1.0 = 1.00390625 (exact in fp32, rounds to 1.0 in bf16).
        x_rc[:, 0] = 1.0
        w_rc[:, 0] = 1.0
        x_rc[:, 1] = 2.0**-8
        w_rc[:, 1] = 1.0
        idx_rc = torch.arange(128, dtype=torch.int64, device=DEVICE)
        out_rc = torch.zeros((128, 64), dtype=torch.float32, device=DEVICE)
        cfg_rc = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        bound_rc = mm_index_add_bf16_cast.bind((x_rc, w_rc, idx_rc, out_rc))
        bound_rc.env.config_spec.tcgen05.search_enabled = True
        src_rc = bound_rc.to_code(cfg_rc)
        self.assertIn(".to(cutlass.BFloat16).to(cutlass.Float32)", src_rc)
        bound_rc.set_config(cfg_rc)
        bound_rc(x_rc, w_rc, idx_rc, out_rc)
        torch.testing.assert_close(out_rc, torch.ones_like(out_rc), rtol=0, atol=1e-4)

        # Verify destination-row upper-bound guard: pos[0]=256 into a [256, 64]
        # view of [257, 64] storage must leave row 256 untouched.
        backing = torch.zeros((257, 64), dtype=torch.bfloat16, device=DEVICE)
        view = backing[:256]
        x_oob = torch.ones((128, 64), dtype=torch.bfloat16, device=DEVICE)
        w_oob = torch.ones((64, 64), dtype=torch.bfloat16, device=DEVICE)
        pos_oob = torch.arange(128, dtype=torch.int64, device=DEVICE)
        pos_oob[0] = 256
        bound_oob = mm_kv_append.bind((x_oob, w_oob, pos_oob, view))
        bound_oob.env.config_spec.tcgen05.search_enabled = True
        bound_oob.set_config(cfg_rc)
        bound_oob(x_oob, w_oob, pos_oob, view)
        self.assertTrue(torch.all(backing[256] == 0))
        self.assertTrue(torch.all(backing[1] == 64.0))
