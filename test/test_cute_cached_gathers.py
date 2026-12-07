"""GPU-free tests of ``cute_cached_gathers``: the ``fuse_two_pass_loads``
AST pass caching a gather through a cached index across a reduction's sweeps
(the same element in each sweep), the cases where it reloads instead, and the
knob's offer on a rolled softmax with a gathered bias rendered on CPU.  The
GPU test of the same softmax is in test_cute_fuse_two_pass_loads.py.
"""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion._compiler.cute.fuse_two_pass_loads import fuse_two_pass_loads
from helion._testing.cute_codegen import cpu_bind
from helion._testing.gather_kernels import gathered_softmax
from helion._testing.gather_kernels import gathered_softmax_args
from helion._testing.gather_kernels import gathered_softmax_config
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _fused_gather(
    between: str = "",
    second_index: str = "",
    *,
    cache_gathers: bool = True,
    rename_groups: dict[str, str] | None = None,
) -> str:
    """Two sweeps that gather ``table`` through an index each loads from
    ``idx``, with ``between`` run between them and ``second_index`` the
    second sweep's own statements before its gather; ``cache_gathers`` as
    ``cute_cached_gathers`` passes it, ``rename_groups`` the names a later
    rename merges."""
    source = f"""
for synthetic_lane_7 in range(8):
    i = (idx.iterator + synthetic_lane_7).load()
    g = (table.iterator + i * 4 + 1).load()
    acc = acc + g
{between}
for synthetic_lane_7 in range(8):
    i2 = (idx.iterator + synthetic_lane_7).load()
{second_index}
    g2 = (table.iterator + i2 * 4 + 1).load()
    (out.iterator + synthetic_lane_7).store(g2 / acc)
"""
    result = fuse_two_pass_loads(
        ast.parse(source).body,
        tensor_dtypes={
            "idx": "cutlass.Int64",
            "table": "cutlass.Float32",
            "out": "cutlass.Float32",
        },
        reload_modes={7: "register"},
        proven_disjoint_tensor_pairs={
            frozenset(pair)
            for pair in (("idx", "out"), ("table", "out"), ("idx", "table"))
        },
        cache_gathers=cache_gathers,
        rename_groups=rename_groups,
    )
    return ast.unparse(ast.Module(body=result, type_ignores=[]))


def test_a_gather_through_a_cached_index_reads_the_cache() -> None:
    # The second sweep loads the same index element as the first, under a
    # name of its own, and gathers the same ``table`` element through it:
    # both loads read the first sweep's caches.
    code = _fused_gather()
    assert "i2 = _fuse_cache_0[(synthetic_lane_7 - 0) // 1]" in code
    assert "g2 = _fuse_cache_1[(synthetic_lane_7 - 0) // 1]" in code
    assert code.count("(table.iterator") == 1


def test_a_gather_reloads_without_cached_gathers() -> None:
    # Without ``cute_cached_gathers`` the index is cached as before and the
    # gather loads from memory in each sweep: the code the fuser wrote before
    # the knob existed.
    code = _fused_gather(cache_gathers=False)
    assert "i2 = _fuse_cache_0[(synthetic_lane_7 - 0) // 1]" in code
    assert "g2 = (table.iterator + i2 * 4 + 1).load()" in code
    assert code.count("(table.iterator") == 2


@pytest.mark.parametrize(
    ("between", "second_index"),
    [
        # A store to the index tensor between the sweeps: the second sweep's
        # index, and so its gather, may read other values.
        ("(idx.iterator + 3).store(0)", ""),
        # A store to the gathered tensor between the sweeps.
        ("(table.iterator + 3).store(1.0)", ""),
        # The second sweep rebinds its index after loading it.
        ("", "    i2 = i2 + 1"),
    ],
)
def test_a_gather_whose_index_or_table_changes_is_not_fused(
    between: str, second_index: str
) -> None:
    code = _fused_gather(between, second_index)
    assert "g2 = (table.iterator + i2 * 4 + 1).load()" in code


def test_an_index_a_rename_merges_with_another_name_is_not_a_token() -> None:
    # ``i2_next`` is renamed to ``i2`` later, so the second sweep binds
    # ``i2`` twice in the emitted code: its gather through ``i2`` must not
    # take the first sweep's cached gather through the original index.
    code = _fused_gather(
        second_index="    i2_next = i2 + 1", rename_groups={"i2_next": "i2"}
    )
    assert "g2 = (table.iterator + i2 * 4 + 1).load()" in code
    assert code.count("(table.iterator") == 2


@pytest.mark.parametrize("store_first", (True, False))
def test_a_gather_through_an_index_overwritten_in_the_first_sweep_reloads(
    store_first: bool,
) -> None:
    # The first sweep reads an index from scratch and then overwrites it
    # (before or after its gather): the later sweep's index load reads the
    # forwarded store, so its gather goes through another value than the
    # first sweep's and must load from memory.
    store = "    (ws.iterator + synthetic_lane_7).store(j)"
    lines = ["    i = (ws.iterator + synthetic_lane_7).load()"]
    gather = ["    g = (table.iterator + i * 4 + 1).load()", "    acc = acc + g"]
    lines += [store, *gather] if store_first else [*gather, store]
    source = "\n".join(
        [
            "for synthetic_lane_7 in range(8):",
            *lines,
            "for synthetic_lane_7 in range(8):",
            "    i2 = (ws.iterator + synthetic_lane_7).load()",
            "    g2 = (table.iterator + i2 * 4 + 1).load()",
            "    (out.iterator + synthetic_lane_7).store(g2 / acc)",
        ]
    )
    result = fuse_two_pass_loads(
        ast.parse(source).body,
        tensor_dtypes={
            "ws": "cutlass.Int32",
            "table": "cutlass.Float32",
            "out": "cutlass.Float32",
        },
        reload_modes={7: "register"},
        proven_disjoint_tensor_pairs={
            frozenset(pair)
            for pair in (("ws", "out"), ("table", "out"), ("ws", "table"))
        },
        forwardable_tensors=("ws",),
        cache_gathers=True,
    )
    code = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert "g2 = (table.iterator + i2 * 4 + 1).load()" in code


def test_a_chain_of_gathers_reads_the_caches() -> None:
    # An index gathered through another (``j = idx2[i]``) and a gather
    # through it: each sweep loads the chain alike, so the later sweep reads
    # all three from the first sweep's caches.
    source = """
for synthetic_lane_7 in range(8):
    i = (idx.iterator + synthetic_lane_7).load()
    j = (idx2.iterator + i).load()
    g = (table.iterator + j).load()
    acc = acc + g
for synthetic_lane_7 in range(8):
    i2 = (idx.iterator + synthetic_lane_7).load()
    j2 = (idx2.iterator + i2).load()
    g2 = (table.iterator + j2).load()
    (out.iterator + synthetic_lane_7).store(g2 / acc)
"""
    tensors = ("idx", "idx2", "table", "out")
    result = fuse_two_pass_loads(
        ast.parse(source).body,
        tensor_dtypes={
            "idx": "cutlass.Int64",
            "idx2": "cutlass.Int64",
            "table": "cutlass.Float32",
            "out": "cutlass.Float32",
        },
        reload_modes={7: "register"},
        proven_disjoint_tensor_pairs={
            frozenset((a, b)) for a in tensors for b in tensors if a < b
        },
        cache_gathers=True,
    )
    code = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert ".load()" in code
    for name in ("i2", "j2", "g2"):
        assert re.search(rf"\b{name} = _fuse_cache_\d+\[", code), code
    assert code.count("(table.iterator") == 1


def test_a_rolled_softmax_gathers_its_bias_once() -> None:
    # Three sweeps over rows of 100 in chunks of 32: the first loads the
    # index and gathers the bias through it, the later ones read both from
    # registers, so the table is read in one place.  The knob is offered,
    # with knob-on witnesses, where a reduction loads through a loaded index.
    bound = cpu_bind(gathered_softmax, gathered_softmax_args("cpu"))
    spec = bound.config_spec
    assert "cute_cached_gathers" in spec._flat_fields()
    group = next(
        g for g in spec.compiler_coverage_groups if g.key == "cute_cached_gathers"
    )
    assert group.witnesses
    code = bound.to_triton_code(gathered_softmax_config("register"))
    assert code.count("table.iterator") == 1, code
    gmem = bound.to_triton_code(gathered_softmax_config("gmem"))
    assert gmem.count("table.iterator") == 3
    # Off, the default: the gather in each sweep, as before the knob.
    off = bound.to_triton_code(gathered_softmax_config("register", cached=False))
    assert off.count("table.iterator") == 3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain_softmax(x: torch.Tensor, out: torch.Tensor) -> None:
    """A softmax over rows of x: no load through a loaded value."""
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32)
        e = torch.exp(row - torch.amax(row, -1, keepdim=True))
        out[tile_m, :] = (e / torch.sum(e, -1, keepdim=True)).to(out.dtype)


def test_cached_gathers_is_not_offered_without_a_gather() -> None:
    # A softmax that loads through no loaded value is not offered the knob.
    x = gathered_softmax_args("cpu")[0]
    plain = cpu_bind(_plain_softmax, (x, torch.empty_like(x)))
    assert "cute_cached_gathers" not in plain.config_spec._flat_fields()
