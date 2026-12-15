"""CPU source-generation coverage of ``examples/paged_attention.py``.

The example folds query tokens and heads into the rows of its tiles, gathers
key / value pages through a block table and runs two tile loops over runtime
ranges under a root ``if``: the MMA dataflow owner lowers it as written.
"""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma_dag as dag
from helion._compiler.cute.autotune.heuristics.cute_mma_dag import CuteMmaDagHeuristic
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.paged_attention_batch import KV_HEAD_FROM_THE_END
from helion._testing.paged_attention_batch import PARTIAL_FULL_TILES
from helion._testing.paged_attention_batch import POOL_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import TABLE_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import example_variant
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import one_element_table_batch
from helion._testing.paged_attention_batch import one_page_pool_batch
from helion._testing.paged_attention_batch import paged_batch
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path
    import types

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# 32 query heads over 8 KV heads (four query rows a token), 128-wide heads,
# 16-key pages: a tile of ``q_block`` tokens has ``4 * q_block`` rows.
_HEADS = {"num_heads": 32, "num_kv_heads": 8, "head_dim": 128}


@functools.cache
def _bound() -> BoundKernel[object]:
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    with cpu_target():
        return cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))


def _source(**config: object) -> str:
    bound = _bound()
    with cpu_target():
        return bound.to_code(helion.Config(**config))


def _normalized(**config: object) -> dict[str, object]:
    bound = _bound()
    with cpu_target(), bound.env:
        return dict(bound.config_spec.normalized_config(helion.Config(**config)))


def _bind(
    module: types.ModuleType, args: tuple[object, ...] | None = None
) -> BoundKernel[object]:
    if args is None:
        args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    with cpu_target():
        return cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))


def _program(bound: BoundKernel[object], blocks: list[int]) -> dag.MmaDagProgram:
    config = helion.Config(block_sizes=blocks)
    with cpu_target(), bound.env, bound.host_function:
        program = dag.match_mma_dag(
            bound.host_function.device_ir.graphs,
            resolve_block_size=lambda block_id: bound.env.block_sizes[
                block_id
            ].from_config(config),
        )
    assert program is not None
    return program


# The page-id load of the boundary loop, as the example writes it.
_PAGE_IDS = "[block_table_offset + tile_p.begin + hl.arange(num_pages_at_once)],"


def test_owner_facts() -> None:
    spec = _bound().config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only
    # The owner leads the domain (the ordinary lowering refuses the folded
    # rows and is last).
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices[0] == "warp"
    assert spec.cute_mma_dag.choices[-1] == "off"
    # q_block, the boundary loop's pages and the full loop's pages size the
    # fragments: rows of 4 * q_block, columns of 16 * pages.
    assert sorted(
        axis.configured[1] for axis in facts.axes if axis.configured is not None
    ) == [1, 4, 16, 16]


def test_program_forms() -> None:
    bound = _bound()
    config = helion.Config(block_sizes=[32, 4, 4])
    with cpu_target(), bound.env, bound.host_function:
        program = dag.match_mma_dag(
            bound.host_function.device_ir.graphs,
            resolve_block_size=lambda block_id: bound.env.block_sizes[
                block_id
            ].from_config(config),
        )
        assert program is not None
        assert program.guard is not None
        assert len(program.scalar_reductions) == 1
        assert [loop.step is not None for loop in program.loops] == [True, True]
        loads = {
            (dot.loop, operand.load.name): operand.load
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None
        }
        query, keys = loads[(0, "q")], loads[(1, "key_cache")]
        # The query tile: tokens (four rows each), then the head within the
        # group, under the sequence's last token.  The page tile: pages
        # through the block table, then the key within the page, under the
        # sequence length (the boundary loop's zero fill).
        assert query.row_map is not None and keys.row_map is not None
        assert [(part.divisor, part.extent) for part in query.row_map.parts] == [
            (4, 32),
            (1, 4),
        ]
        assert len(query.row_map.limits) == 1
        assert [(part.divisor, part.extent) for part in keys.row_map.parts] == [
            (16, 4),
            (1, 16),
        ]
        assert keys.row_map.parts[0].table is not None
        assert keys.row_map.parts[0].table.name == "block_tables_flat"
        # ... and under the boundary loop's tile mask (the pages at or past
        # the range's end): a limit over the keys, one over the pages.
        assert [limit.divisor for limit in keys.row_map.limits] == [1, 16]
        # The full-pages loop's tiles take no limit: it runs whole trips.
        assert loads[(0, "key_cache")].row_map is not None
        assert not loads[(0, "key_cache")].row_map.limits
        assert [loop.whole_trips for loop in program.loops] == [True, False]
        (store,) = program.stores
        assert store.access.row_map is not None
        assert store.access.row_map.limits == query.row_map.limits


@pytest.mark.parametrize("blocks", [[32, 4, 4], [1, 4, 4], [4, 2, 2]])
def test_tile_only_config_runs_on_the_owner(blocks: list[int]) -> None:
    # The example lists configs written for another backend: tiles alone.
    # They take the owner with warps and stages that run the tile.
    config = _normalized(block_sizes=blocks)
    assert config["cute_mma_dag"] == "warp"
    facts = _bound().config_spec.cute_mma_dag_facts
    assert facts is not None
    sizes = dict(zip(sorted(facts.configured_blocks), blocks, strict=True))
    assert (
        dag.mma_dag_config_reason(
            facts, sizes, config["cute_mma_dag_warps"], config["cute_mma_dag_stages"]
        )
        is None
    )


def test_seeds_run_on_the_owner() -> None:
    bound = _bound()
    with cpu_target(), bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    assert all(seed.config["cute_mma_dag"] != "off" for seed in seeds)
    assert any(seed.config["cute_mma_dag"] == "warp" for seed in seeds)


def test_warp_source() -> None:
    source = _source(block_sizes=[4, 2, 2], cute_mma_dag="warp")
    assert "_helion_mma_dag" in source and "tcgen05" not in source
    # Every thread forms its row's address from the folded dims: the page
    # through the block table, the key within it.
    assert "ldg_s32(block_tables_flat.iterator.toint()" in source
    assert "cp_async_16" in source
    # A decode tile's four rows ride a sixteen-row fragment.
    assert (
        _normalized(block_sizes=[1, 4, 4], cute_mma_dag="warp")["cute_mma_dag"]
        == "warp"
    )


def test_tile_mask_of_the_page_loops() -> None:
    # ``hl.arange(pages)`` is the tile of its page loop: Helion masks the
    # slots of a last tile at or past the range's end.  A page tile takes
    # that mask as a row limit over its pages -- the id of a page past the
    # range is not read (the slot may lie past the block table) and the
    # packets of its rows are zero fills -- unless the loop's range is
    # proved to hold whole tiles.
    program = _program(_bound(), [32, 4, 4])
    keys = {
        dot.loop: operand.load
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.name == "key_cache"
    }
    # The full-pages loop: ``minimum((diag // (pages * 16)) * pages,
    # num_blocks)`` is the first operand under the root guard.  The boundary
    # loop: the sequence's length over the keys (its zero fill) and the
    # range's end over the pages.
    assert [loop.whole_trips for loop in program.loops] == [True, False]
    assert not keys[0].row_map.limits and 0 in keys[0].loops
    assert [(limit.divisor, limit.part) for limit in keys[1].row_map.limits] == [
        (1, -1),
        (16, 0),
    ]
    source = _source(block_sizes=[4, 2, 2], cute_mma_dag="warp")
    assert "ldg_s32_pred(block_tables_flat.iterator.toint()" in source
    assert re.search(
        r"md_ok\w* = cutlass\.Int32\(1\) if .* < md_scalar and .* // 16 < md_bound_1 "
        r"else cutlass\.Int32\(0\)",
        source,
    )
    assert "ldg_s32(block_tables_flat.iterator.toint()" in source
    # The kernel asserts what the matcher proved: a full-pages range that
    # is no multiple of its step has no trip count.  The boundary loop
    # rounds a partial last trip up.
    assert (
        "md_tc // _BLOCK_SIZE_2 if md_tc % _BLOCK_SIZE_2 == cutlass.Int64(0) "
        "else cutlass.Int64(-1)"
    ) in source
    assert (
        "md_tc_2 // _BLOCK_SIZE_1 + (cutlass.Int64(0) if md_tc_2 % _BLOCK_SIZE_1 "
        "== cutlass.Int64(0) else cutlass.Int64(1))"
    ) in source
    # A count that does not fit the loop's Int32 index is none either.  The
    # kernel stops behind the root guard, where the loops are to run: a
    # padding query block computes bounds the kernel does not use.
    for trips in ("md_trips0", "md_trips1"):
        assert (
            f"{trips} = cutlass.Int32(" in source
            and "<= cutlass.Int64(2147483647) else cutlass.Int64(-1))" in source
        )
        assert source.count(f"if {trips} < 0:") == 1
        (stop,) = re.findall(rf"\n        if {trips} < 0:\n            (.*)\n", source)
        assert "trap;" in stop


# The example's full-pages range, and edits of it.
_RANGE = "            full_pages = torch.minimum(full_pages, num_blocks)\n"


@pytest.mark.parametrize(
    ("name", "edits", "whole"),
    [
        ("example", (), True),
        # No minimum: a multiple of the step as written.
        ("multiple", ((_RANGE, ""),), True),
        # The step of the other page loop; a bound one page short; a range
        # that is not rounded to whole tiles.
        (
            "other_step",
            ((") * num_pages_at_once_full\n", ") * num_pages_at_once\n"),),
            False,
        ),
        (
            "short_bound",
            ((_RANGE, _RANGE.replace("num_blocks)", "num_blocks - 1)")),),
            False,
        ),
        ("unrounded", PARTIAL_FULL_TILES, False),
    ],
)
def test_whole_range_proof(
    tmp_path: Path, name: str, edits: tuple[tuple[str, str], ...], whole: bool
) -> None:
    bound = _bind(example_variant(tmp_path, name, *edits)) if edits else _bound()
    assert bound.config_spec.cute_mma_dag_facts is not None
    program = _program(bound, [32, 4, 4])
    assert program.loops[0].whole_trips is whole
    keys = next(
        operand.load
        for dot in program.dots
        if dot.loop == 0
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.name == "key_cache"
    )
    assert bool(keys.row_map.limits) is not whole


def test_partial_full_tiles_take_the_tile_mask(tmp_path: Path) -> None:
    # A full-pages range that is no whole number of tiles (the kernel masks
    # the scores of the slots past it).  Its tiles take the loop's tile mask
    # alone: every packet is staged under its page's predicate, and the
    # loop's trips round up.
    bound = _bind(example_variant(tmp_path, "partial", *PARTIAL_FULL_TILES))
    program = _program(bound, [4, 2, 2])
    keys = next(
        operand.load
        for dot in program.dots
        if dot.loop == 0
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.name == "key_cache"
    )
    assert [(limit.divisor, limit.part) for limit in keys.row_map.limits] == [(16, 0)]
    with cpu_target():
        source = bound.to_code(
            helion.Config(block_sizes=[4, 2, 2], cute_mma_dag="warp")
        )
    assert "ldg_s32_pred(block_tables_flat" in source
    assert "ldg_s32(block_tables_flat" not in source
    assert (
        "md_tc // _BLOCK_SIZE_2 + (cutlass.Int64(0) if md_tc % _BLOCK_SIZE_2 "
        "== cutlass.Int64(0) else cutlass.Int64(1))"
    ) in source


def test_alias_guard_names_the_tables() -> None:
    # The page table and the rank sum's input are read ahead of the stores
    # like every load: the launch refuses an output sharing their storage.
    (plan,) = re.findall(
        r"\{'kind': 'helion_mma_dag_alias', 'tensor_names': \[([^\]]*)\]",
        _source(block_sizes=[4, 2, 2], cute_mma_dag="warp"),
    )
    assert "'block_tables_flat'" in plan and "'cu_seqlens_q'" in plan


def test_unaligned_folded_tile_is_declined() -> None:
    # Queries one element into their allocation cannot be staged as 16-byte
    # packets, and the synchronous pass has no row map.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    q = args[0]
    assert isinstance(q, torch.Tensor)
    backing = torch.empty(q.numel() + 1, dtype=q.dtype)
    shifted = (backing[1:].view(q.shape), *args[1:])
    with cpu_target():
        bound = cpu_bind(
            module.paged_attention_kernel, kernel_arguments(module, shifted)
        )
        with pytest.raises(helion.exc.BackendUnsupported, match="folded operand tile"):
            bound.to_code(helion.Config(block_sizes=[4, 2, 2], cute_mma_dag="warp"))


def test_table_forms_the_matcher_refuses(tmp_path: Path) -> None:
    # ``torch.add(..., alpha=2)`` is not ``base + hl.arange(E)``.
    scaled = example_variant(
        tmp_path,
        "alpha",
        (
            _PAGE_IDS,
            (
                "[torch.add(hl.arange(num_pages_at_once), block_table_offset "
                "+ tile_p.begin, alpha=2)],"
            ),
        ),
    )
    assert _bind(scaled).config_spec.cute_mma_dag_facts is None
    # An ``extra_mask`` of the table load is not decoded (the slots past the
    # range are the loop's mask).
    masked = example_variant(
        tmp_path,
        "masked",
        (
            _PAGE_IDS,
            (
                _PAGE_IDS + "\n                    extra_mask=tile_p.begin "
                "+ hl.arange(num_pages_at_once) < num_blocks,"
            ),
        ),
    )
    assert _bind(masked).config_spec.cute_mma_dag_facts is None
    # A slot past a row limit is not read, and the predicated read is of
    # int32: an int64 table under a limit is not the owner's.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    wide = (*args[:3], args[3].to(torch.int64), *args[4:])
    assert _bind(module, wide).config_spec.cute_mma_dag_facts is None


def test_zero_fill_limit_looked_up_in_the_loop(tmp_path: Path) -> None:
    # The page tiles of this boundary loop sit at one address in every
    # iteration; only the bound of their zero fill is read inside the loop
    # (a lookup declared there names no loop index).  The tiles are staged
    # inside the loop all the same: the lookup has no value ahead of it.
    module = example_variant(
        tmp_path,
        "loop_limit",
        (_PAGE_IDS, "[block_table_offset + hl.arange(num_pages_at_once)],"),
        (
            "kv_pos = tile_p.begin * page_size + hl.arange(block_n)",
            "kv_pos = hl.arange(block_n)",
        ),
        (
            "k = torch.where(kv_pos[:, None] < seq_len, k, pad)",
            "k = torch.where(kv_pos[:, None] < seq_lens[seq_idx], k, pad)",
        ),
        (
            "v = torch.where(kv_pos[:, None] < seq_len, v, pad)",
            "v = torch.where(kv_pos[:, None] < seq_lens[seq_idx], v, pad)",
        ),
    )
    bound = _bind(module)
    assert bound.config_spec.cute_mma_dag_facts is not None
    program = _program(bound, [32, 4, 4])
    staged = {
        (dot.loop, operand.load.name): operand.load
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.row_map is not None
    }
    for name in ("key_cache", "value_cache"):
        # The zero fill's limit names the loop its bound is read in; the
        # tile mask names it too (the page index is the loop's tile).
        zero_fill, mask = staged[(1, name)].row_map.limits
        assert (zero_fill.part, zero_fill.loops) == (-1, (1,))
        assert (mask.part, mask.loops) == (0, (1,))
        assert 1 in staged[(1, name)].loops


def test_scalar_entry_of_a_folded_load_counts_from_the_end(tmp_path: Path) -> None:
    # The KV head is the scalar entry of the folded key and value loads.  An
    # entry that can be negative counts from the end of its dim, as in the
    # owner's other accesses (``Subscript.end``): written as
    # ``kv_head - num_kv_heads`` it names the same head, and the tiles'
    # addresses select it.  The example's own entry is never negative and
    # has no select.
    def head_ends(bound: BoundKernel[object]) -> set[object]:
        program = _program(bound, [32, 4, 4])
        loads = [
            operand.load
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None and operand.load.row_map is not None
        ]
        return {
            load.subscripts[2].end
            for load in loads
            if load.name in ("key_cache", "value_cache")
        }

    select = "+ cutlass.Int64(8) >= 0 else"
    assert head_ends(_bound()) == {None}
    assert select not in _source(block_sizes=[4, 2, 2])
    bound = _bind(example_variant(tmp_path, "from_the_end", *KV_HEAD_FROM_THE_END))
    assert bound.config_spec.cute_mma_dag_facts is not None
    assert head_ends(bound) == {8}
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[4, 2, 2]))
    assert "tcgen05" not in source
    # The key and the value tile of either loop.
    assert source.count(select) == 4


def test_scalar_of_a_tile_in_a_folded_load_is_no_tile(tmp_path: Path) -> None:
    # A scalar taken from a root tile names the tile's block, and is an
    # entry of one element, not the tile.  With ungrouped heads (tiles of
    # one head) the key load's head written as tile_h.begin or tile_h.id
    # is a scalar entry.  tile_h.end is no uniform expression, and the
    # load is not the owner's: taken for the tile, it read the tile's own
    # head, one before the end.
    args = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=4, num_kv_heads=4, head_dim=128
    )
    for entry, mine in (("begin", True), ("id", True), ("end", False)):
        module = example_variant(
            tmp_path,
            f"head_{entry}",
            (
                "k = key_cache[page_ids, :, kv_head, :]",
                f"k = key_cache[page_ids, :, tile_h.{entry}, :]",
            ),
        )
        bound = _bind(module, args)
        assert (bound.config_spec.cute_mma_dag_facts is not None) == mine, entry
        if not mine:
            continue
        program = _program(bound, [4, 2, 2])
        keys = [
            operand.load
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None and operand.load.name == "key_cache"
        ]
        assert len(keys) == 2
        for load in keys:
            assert load.subscripts[2].kind == "scalar"
            assert all(part.position != 2 for part in load.row_map.parts)


def test_table_of_one_element_is_read_at_its_element(tmp_path: Path) -> None:
    # An unmasked index tensor into a dim of one element reads the only
    # element, whatever it holds: Triton's offset has no term for the dim.
    # The folded rows read their table the same way: every page slot of a
    # block table of one element reads that element, and no slot past it.
    module = example_variant(tmp_path, "table_size", *TABLE_SIZE_SPECIALIZED)
    one, full, _two = one_element_table_batch(**_HEADS)
    read = "block_tables_flat.iterator.toint()"
    for args, indexed in ((one, False), (full, True)):
        bound = _bind(module, args)
        assert bound.config_spec.cute_mma_dag_facts is not None
        with cpu_target():
            source = bound.to_code(helion.Config(block_sizes=[4, 2, 2]))
        assert "tcgen05" not in source
        reads = [line for line in source.splitlines() if read in line]
        assert reads
        assert all((f"{read} +" in line) == indexed for line in reads)


def test_dim_of_one_element_takes_no_index(tmp_path: Path) -> None:
    # The same for the dim the page ids index: every page slot of a pool of
    # one page reads that page.  Its rows take no page index, and the block
    # table, which names nothing else, is not read.
    module = example_variant(tmp_path, "pool_size", *POOL_SIZE_SPECIALIZED)
    one, _named_twice, whole = one_page_pool_batch(**_HEADS)
    read = "block_tables_flat.iterator.toint()"
    for args, indexed in ((one, False), (whole, True)):
        bound = _bind(module, args)
        assert bound.config_spec.cute_mma_dag_facts is not None
        with cpu_target():
            source = bound.to_code(helion.Config(block_sizes=[4, 2, 2]))
        assert "tcgen05" not in source
        assert (read in source) == indexed


# The full-pages loop's tile size, and a query tile read inside that loop
# through an index table, at an address no iteration changes.
_FULL_BLOCK_N = "                block_n = num_pages_at_once_full * page_size\n"
_LOOP_QUERY = """\
                tokens = hl.load(
                    block_tables_flat,
                    [query_start + q_block_offset + hl.arange(q_block_size)],
                )
                tokens = tokens.view([q_block_size]).to(torch.int64)
                qf = hl.load(q, [tokens, head_idx, hl.arange(head_dim)])
                qf = qf.flatten(start_dim=0, end_dim=1)
"""
_FULL_SCORES = """\
                scores = hl.dot(qt, k, out_dtype=torch.float32) * scale
                m_new = torch.maximum(m_i, torch.amax(scores, 1))
"""


def test_tile_declared_in_a_loop_is_staged_inside_it(tmp_path: Path) -> None:
    # The query tile of this full-pages loop is read inside the loop, its
    # rows through a table, at one address in every iteration: an index of
    # the query block's size, which is no tile of the loop.  The loop may
    # run no iteration (a query block with no full tile), and the kernel
    # then reads neither the table slots nor the rows they name: the tile
    # keeps the loop that declares it.
    module = example_variant(
        tmp_path,
        "loop_query",
        (_FULL_BLOCK_N, _FULL_BLOCK_N + _LOOP_QUERY),
        (_FULL_SCORES, _FULL_SCORES.replace("hl.dot(qt, k", "hl.dot(qf, k")),
    )
    bound = _bind(module)
    assert bound.config_spec.cute_mma_dag_facts is not None
    program = _program(bound, [4, 2, 2])
    queries = {
        dot.loop: operand.load
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.name == "q"
    }
    assert queries[0].row_map.parts[0].table is not None
    assert queries[0].row_map.loops == (0,) and queries[0].loops == {0}
    # (The boundary loop reads the example's tile, staged at the root.)
    assert queries[1].row_map.loops == () and not queries[1].loops
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[4, 2, 2]))
    # No table slot is read ahead of the first loop's trip test.
    root, loops = source.split("\n        if 0 < md_trips0:\n", 1)
    assert "ldg_s32(block_tables_flat.iterator.toint()" not in root
    assert "ldg_s32(block_tables_flat.iterator.toint()" in loops


def test_wide_leading_tile_needs_a_row_map() -> None:
    # A leading group wider than one coordinate reaches a tile only folded
    # into its rows: a batch of matrices tiled two at a time is not the
    # owner's (it would compute one matrix a pair).
    def bmm_pairs(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        for tile_z, tile_y, tile_x in hl.tile(
            [a.size(0), a.size(1), b.size(2)], block_size=[2, None, None]
        ):
            out[tile_z, tile_y, tile_x] = torch.bmm(
                a[tile_z, tile_y, :], b[tile_z, :, tile_x]
            )

    a = torch.empty((8, 128, 64), dtype=torch.bfloat16)
    b = torch.empty((8, 64, 128), dtype=torch.bfloat16)
    out = torch.empty((8, 128, 128), dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(bmm_pairs, backend="cute", static_shapes=True),
            (a, b, out),
        )
    assert bound.config_spec.cute_mma_dag_facts is None
