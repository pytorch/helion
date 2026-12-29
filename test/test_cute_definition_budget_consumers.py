from __future__ import annotations

import ast
from copy import deepcopy

import pytest

from test.test_cute_interchanged_store_dce import _PAIRS
from test.test_cute_interchanged_store_dce import _interchanged
from test.test_cute_interchanged_store_dce import _program

from helion._compiler.cute._ast_pass_utils import names_read
from helion._compiler.cute.fuse_two_pass_loads import _canonical_load_text
from helion._compiler.cute.fuse_two_pass_loads import _CuteFuseTwoPassLoads
from helion._compiler.cute.fuse_two_pass_loads import fuse_two_pass_loads
from helion._compiler.cute.interchanged_store_dce import eliminate_interchanged_stores
from helion._compiler.cute.lane_loops.markers import _is_lane_reduce_marker_assign
from helion._compiler.cute.lane_loops.split import _lane_split_reorders_aliasing_memory
from helion._compiler.cute.persistent_branch_vec import _definition_snapshots
from helion._compiler.cute.persistent_branch_vec import _freeze_definition

pytestmark = pytest.mark.cpu_only


def test_the_key_of_a_nested_gather_does_not_quote_the_index():
    # Each idx = table[idx + idx] names the load before it twice.
    fuser = _CuteFuseTwoPassLoads()
    load = ast.parse("(table.iterator + (idx + idx)).load()", mode="eval").body
    keys = ["(indices.iterator + lane).load()"]
    for _ in range(12):
        definitions = {"idx": fuser._load_token(keys[-1])}
        key = _canonical_load_text(load, {}, definitions, tensor_dtypes={})
        assert key is not None and len(key) < 200
        assert set(fuser._token_keys(key)) == {keys[-1]}
        assert "lane" in names_read(ast.parse(key, mode="eval"))
        keys.append(key)
    assert len(set(keys)) == len(keys)


def _doubling_assignments(depth):
    source = ["budget_0 = base"]
    source.extend(
        f"budget_{i} = budget_{i - 1} + budget_{i - 1}" for i in range(1, depth + 1)
    )
    return ast.parse("\n".join(source)).body


def _balanced_sum(name, depth):
    result = ast.Name(id=name, ctx=ast.Load())
    for _ in range(depth):
        result = ast.BinOp(left=result, op=ast.Add(), right=deepcopy(result))
    return ast.fix_missing_locations(result)


@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("site", ["prefix", "body"])
@pytest.mark.parametrize("depth", [3, 12])
def test_interchanged_store_budget_is_spent_on_the_coverage(depth, site, read):
    """A value whose expression is too large to expand keeps the first pass's
    store only where the serial loop's bound (``prefix``) or the store's
    address (``body``) reads it."""
    first, serial, final, candidates = _interchanged(_program())
    final_serial = final[-1]
    final_lane = final_serial.body[-1]
    additions = _doubling_assignments(depth)
    assert (_definition_snapshots(additions) is None) == (depth == 12)
    if site == "prefix":
        first.body[:0] = additions
        final[:0] = deepcopy(additions)
        name, owners = "rows", (serial.iter, final_serial.iter)
    else:
        serial.body[:0] = additions
        final_lane.body[:0] = deepcopy(additions)
        candidates = {index + len(additions) for index in candidates}
        name, owners = "col", (serial, final_lane)
    if read:
        for owner in owners:
            for node in ast.walk(owner):
                if (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Load)
                    and node.id == name
                ):
                    node.id = f"budget_{depth}"
    before = ast.dump(ast.Module(body=[first, *final], type_ignores=[]))
    removed = eliminate_interchanged_stores(
        first, serial, final, candidates, _PAIRS, set()
    )
    assert removed == (0 if read and depth == 12 else 1)
    if not removed:
        assert ast.dump(ast.Module(body=[first, *final], type_ignores=[])) == before


@pytest.mark.parametrize("site", ["bound", "address"])
@pytest.mark.parametrize("depth", [3, 12])
def test_interchanged_store_budget_preserves_unproved_passes(site, depth):
    first, serial, final, candidates = _interchanged(_program())
    final_serial = final[-1]
    final_lane = final_serial.body[-1]
    if site == "bound":
        expression = _balanced_sum("rows", depth)
        serial.iter.args[0] = expression
        final_serial.iter.args[0] = deepcopy(expression)
        assert (_freeze_definition(expression, {}) is None) == (depth == 12)
    else:
        expression = _balanced_sum("index", depth)
        for loop in (serial, final_lane):
            for node in ast.walk(loop):
                if (
                    isinstance(node, ast.BinOp)
                    and ast.unparse(node.left) == "output.iterator"
                ):
                    node.right = deepcopy(expression)
        assert (_freeze_definition(expression, {}) is None) == (depth == 12)
    before = ast.dump(ast.Module(body=[first, *final], type_ignores=[]))
    removed = eliminate_interchanged_stores(
        first, serial, final, candidates, _PAIRS, set()
    )
    assert removed == (1 if depth == 3 else 0)
    if depth == 12:
        assert ast.dump(ast.Module(body=[first, *final], type_ignores=[])) == before


@pytest.mark.parametrize("depth", [3, 12])
def test_two_pass_snapshot_budget_keeps_original_global_loads(depth, monkeypatch):
    monkeypatch.delenv("HELION_FUSER_MODE", raising=False)
    body = ast.parse(
        """
for synthetic_lane_7 in cutlass.range_constexpr(8):
    lane_index = lane_base + cutlass.Int32(synthetic_lane_7)
    before = _helion_persistent_branch_vec_load(7, 8, 'cutlass.BFloat16', '', x.iterator + lane_index, (x.iterator + lane_index).load())
for synthetic_lane_7 in cutlass.range_constexpr(8):
    lane_index = lane_base + cutlass.Int32(synthetic_lane_7)
    after = _helion_persistent_branch_vec_load(7, 8, 'cutlass.BFloat16', '', x.iterator + lane_index, (x.iterator + lane_index).load())
    updated = after + delta
    _helion_persistent_branch_vec_store(7, 8, 'cutlass.BFloat16', x.iterator + lane_index, updated, None)
"""
    ).body
    additions = _doubling_assignments(depth)
    body[1].body[:0] = additions
    assert (_definition_snapshots(additions) is None) == (depth == 12)
    before = ast.dump(ast.Module(body=body, type_ignores=[]))
    result = fuse_two_pass_loads(
        body, tensor_dtypes={"x": "cutlass.BFloat16"}, reload_modes={7: "register"}
    )
    code = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert ("_fuse_cache_" in code) == (depth == 3)
    assert code.count("_helion_persistent_branch_vec_load") == (1 if depth == 3 else 2)
    if depth == 12:
        assert ast.dump(ast.Module(body=result, type_ignores=[])) == before


@pytest.mark.parametrize("depth", [3, 12])
@pytest.mark.parametrize("address_dependent", [False, True])
def test_lane_split_budget_retains_aliasing_memory_order(depth, address_dependent):
    offset = f"lane + budget_{depth}" if address_dependent else "lane"
    body = (
        _doubling_assignments(depth)
        + ast.parse(
            f"""
value = (x.iterator + {offset}).load()
reduced = _helion_lane_reduce(value, 'sum', 0.0, threads_in_group=1)
(x.iterator + {offset}).store(reduced + budget_{depth})
"""
        ).body
    )
    index = len(body) - 2
    marker = _is_lane_reduce_marker_assign(body[index])
    assert marker is not None
    assert _lane_split_reorders_aliasing_memory(
        body, [(index, marker)], set(), "lane", 8, {}
    ) == (address_dependent and depth == 12)
