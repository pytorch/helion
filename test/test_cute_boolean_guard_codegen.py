from __future__ import annotations

import ast
import copy
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from .test_cute_bounded_cache_codegen import _bound
from .test_cute_bounded_cache_codegen import _config
from .test_cute_bounded_cache_codegen import _cpu_target
import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_source import expanded_guard_terms
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


class _FlattenConjunctions(ast.NodeTransformer):
    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        if isinstance(node.op, ast.And):
            values = []
            for value in node.values:
                if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.And):
                    values.extend(value.values)
                else:
                    values.append(value)
            node.values = values
        return node


def _comparable(source: str) -> str:
    module = ast.parse(source)
    module.body = [
        statement
        for statement in module.body
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Attribute)
            and statement.targets[0].attr == "_helion_cute_source_hash"
        )
    ]
    return ast.dump(_FlattenConjunctions().visit(module))


def _long_guards(source: str) -> list[ast.BoolOp]:
    return [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.BoolOp)
        and isinstance(node.op, ast.And)
        and len(node.values) >= 8
    ]


@pytest.mark.parametrize("mode", ["scalar", "bounded_layout", "resident"])
def test_actual_reduction_codegen_only_changes_boolean_tree_and_source_hash(mode):
    width, threads = (2048, 256) if mode == "resident" else (4096, 512)
    config = _config(mode, width=width, threads=threads, rows=2, vector=8)
    with _cpu_target():
        bound = _bound(shape=(4096, 4096))
        with patch(
            "helion._compiler.cute.boolean_guards.reassociate_boolean_guards",
            side_effect=lambda body: body,
        ):
            before = bound.to_code(config)
        after = bound.to_code(config)
    assert before != after
    assert _long_guards(before)
    assert not _long_guards(after)
    assert _comparable(before) == _comparable(after)


@pytest.mark.parametrize("vector", [8, 16])
def test_guards_after_split_lane_loops_stay_pairs(vector: int) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def softmax_of_product(
        a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        for tile_m in hl.tile(a.size(0)):
            acc = hl.zeros([tile_m, b.size(0)], dtype=torch.float32)
            for tile_k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[:, tile_k].T)
            scale = torch.exp(acc - torch.amax(acc, -1).reshape([tile_m, 1]))
            out[tile_m, :] = scale / torch.sum(scale, -1).reshape([tile_m, 1])
        return out

    # The 97 columns are split into three lane loops (the product, the maximum
    # and the sum), which each write mask_2. The packet of the product is
    # guarded by one test for each of its lanes,
    #     if mask_1 and lane_base_3 + 0 < 300 and ... and mask_2 and ...:
    # 12 terms for eight lanes and 20 for 16. CUTLASS expands 12 flat terms
    # into 4^11 copies of the first, so the kernel did not compile in minutes.
    with _cpu_target():
        bound = softmax_of_product._bind_isolated(
            (
                torch.empty((255, 300), dtype=torch.bfloat16),
                torch.empty((97, 300), dtype=torch.bfloat16),
                torch.empty((255, 97)),
            )
        )
        code = bound.to_code(
            helion.Config(
                block_sizes=[2, 512],
                num_threads=[2, 32, 4],
                cute_vector_widths=[1, 1, vector],
            )
        )
    assert "_helion_affine_load" in code
    assert not _long_guards(code)


def _store_where_either(x, first, second, total, out):
    for row in hl.tile(2, block_size=2):
        i = hl.arange(64) + 64 * row.index[:, None]
        v = x[i]
        total[row] = v.sum(-1)
        hl.store(out, [i], v + 1, extra_mask=first[row][:, None] | second[row][:, None])


def test_the_bounds_of_a_packet_beside_a_mask_are_computed_in_parts():
    """No fact says that the mask of the store, ``v_5``, is Boolean.  All 17 terms of the
    guard stayed in one chain, which DSL 4.8 has not compiled after minutes::

        if lane + 0 + v_1 < 129 and ... and lane + 15 + v_1 < 129 and v_5:
    """
    masks = [torch.empty(2, dtype=torch.bool) for _ in range(2)]
    args = (torch.empty(129), *masks, torch.empty(2), torch.empty(129))
    kernel = helion.kernel(_store_where_either, backend="cute", static_shapes=True)
    config = helion.Config(num_threads=[4], cute_vector_widths=[16, 4])
    with cpu_target():
        source = cpu_bind(kernel, args).to_code(config)
    assert source.count("< 129") >= 16 and "_helion_guard_0 = " in source
    assert expanded_guard_terms(source) < 10_000


def test_actual_guarded_bundle_preserves_zero_tail_and_oversized_launch_abi():
    config = _config("bounded_layout", threads=512, rows=2, vector=8)
    with _cpu_target():
        bound = _bound(shape=(4096, 4096))
        with patch(
            "helion._compiler.cute.boolean_guards.reassociate_boolean_guards",
            side_effect=lambda body: body,
        ):
            before = bound.to_code(config)
        after = bound.to_code(config)
        assert _comparable(before) == _comparable(after)
        modules = [PyCodeCache.load(source) for source in (before, after)]
        for columns in (0, 1, 513, 4096, 4097):
            tensor = torch.empty((3, columns), dtype=torch.bfloat16)
            records = []
            for module in modules:
                calls = []

                def capture(kernel, grid, *arguments, _calls=calls, **keywords):
                    _calls.append((kernel, grid, arguments, keywords))

                output = module.row_softmax(tensor, _launcher=capture)
                assert len(calls) == 1
                kernel, grid, arguments, keywords = calls[0]
                assert arguments[0] is tensor and arguments[1] is output
                assert output.shape == tensor.shape and output.dtype == tensor.dtype
                expected = (
                    module._helion_row_softmax_bounded
                    if 0 < columns <= 4096
                    else module._helion_row_softmax
                )
                assert kernel is expected
                records.append(
                    (kernel.__name__, grid, arguments[2:], copy.deepcopy(keywords))
                )
            assert records[0] == records[1]
            assert records[0][1] == (2,)
            assert records[0][2] == (3, columns)
            assert records[0][3]["block"] == (512, 2, 1)
