"""CPU source-generation coverage of ``examples/paged_attention.py``.

The example folds query tokens and heads into the rows of its tiles, gathers
key / value pages through a block table and runs two tile loops over runtime
ranges under a root ``if``: the MMA dataflow owner lowers it in the warp
mode at any tile and in the tensor-memory mode at 64 or 128 fragment rows.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import random
import re
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource

import helion
from helion._compiler.cute import cute_mma_dag as dag
from helion._compiler.cute import cute_mma_dag_tcgen05_regions as regions
from helion._compiler.cute import ir_passes
from helion._compiler.cute.autotune.heuristics.cute_mma_dag import CuteMmaDagHeuristic
from helion._compiler.cute.cute_mma_dag_tcgen05 import _configured_ladder
from helion._compiler.cute.cute_mma_dag_tcgen05 import _tma_dims
from helion._compiler.cute.cute_mma_dag_tcgen05 import tcgen05_repair
from helion._compiler.cute.memory_ops import (
    _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
)
from helion._compiler.cute.memory_ops import _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
from helion._compiler.cute.memory_ops import runtime_tensor_has_specialized_alignment
from helion._compiler.cute.memory_ops import tensor_has_specialized_base_alignment
from helion._compiler.cute.memory_ops import tensor_has_specialized_dim_multiple
from helion._compiler.cute.state import cute_env_state
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_offline import compile_offline
from helion._testing.paged_attention_batch import KV_HEAD_FROM_THE_END
from helion._testing.paged_attention_batch import PARTIAL_FULL_TILES
from helion._testing.paged_attention_batch import POOL_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import TABLE_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import example_variant
from helion._testing.paged_attention_batch import fused_projection_query
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import one_element_table_batch
from helion._testing.paged_attention_batch import one_page_pool_batch
from helion._testing.paged_attention_batch import paged_batch
from helion._testing.paged_attention_batch import shared_page_batch
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    import types

    from helion._compiler.compile_environment import CompileEnvironment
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
# The example's store, and one whose token rows are read from a table.
_STORE = """\
            hl.store(
                out,
                [q_idx, tile_h.index, hl.arange(head_dim)],
                acc.view([q_block_size, num_queries_per_kv, head_dim]),
                extra_mask=q_mask,
            )
"""
_TABLE_STORE = """\
            rows = hl.load(
                block_tables_flat,
                [query_start + q_block_offset + hl.arange(q_block_size)],
            )
            rows = rows.view([q_block_size]).to(torch.int64)
            hl.store(
                out,
                [rows, tile_h.index, hl.arange(head_dim)],
                acc.view([q_block_size, num_queries_per_kv, head_dim]),
            )
"""


def test_owner_facts() -> None:
    spec = _bound().config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only
    # The warp mode leads the domain (it runs every tile).  The ordinary
    # lowering refuses the folded rows, and over the runtime extents of the
    # example's dynamic shapes it is no value at all: the binding keys none
    # of the facts it reads.
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("warp", "tcgen05")
    # q_block, the boundary loop's pages and the full loop's pages size the
    # fragments: rows of 4 * q_block, columns of 16 * pages.
    assert sorted(
        axis.configured[1] for axis in facts.axes if axis.configured is not None
    ) == [1, 4, 16, 16]
    assert facts.tcgen05 is not None and facts.tcgen05.regions
    # The full-pages loop takes the lookahead schedule; the boundary loop,
    # whose page tiles a row limit zeroes, keeps program order.
    assert facts.tcgen05.ahead_loops == (0,)


def test_one_binding_serves_every_size_of_a_bucket() -> None:
    # Decodes of one ``(q_block_padded_size, num_seqs_padded)`` bucket at
    # sizes of other residues -- four and three tokens, pools of twelve,
    # one and thirteen pages, tables of other lengths: the owner lowers
    # every config and reads no input size the binding leaves out, so one
    # binding serves them, as on Triton.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    kernel = module.paged_attention_kernel
    batches = (
        paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS),
        shared_page_batch([1] * 3, [5, 16, 9], **_HEADS),
        paged_batch([1] * 4, [100, 3, 17, 33], **_HEADS),
    )
    kernel.reset()
    try:
        with (
            cpu_target(),
            patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False),
        ):
            bound, *others = [
                kernel.bind(kernel_arguments(module, args)) for args in batches
            ]
    finally:
        kernel.reset()
    assert all(other is bound for other in others)
    env = bound.env
    assert cute_env_state(env).runtime_owner_only
    assert "input_tensor_metadata" not in env.compiler_fact_specialization_facts
    # Each input's base residue and strides are keyed, not its sizes.
    assert (
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        not in env.runtime_input_specializations
    )
    signatures = env.bound_runtime_input_specialization_results[
        _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
    ]
    assert isinstance(signatures, tuple) and len(signatures) == 6
    assert all(
        signature is not None and signature[0] == 0 and signature[1] is None
        for signature in signatures
    )
    # The ordinary lowering's knobs are no coordinates of the search, and
    # cover no config with the mode off: the one group, the launch-bounds
    # hint's, pairs the owner's decoded default.
    spec = bound.config_spec
    assert [group.mechanism for group in spec.compiler_coverage_groups] == [
        "cute.matmul_min_blocks"
    ]
    assert {
        witness.carrier.config["cute_mma_dag"]
        for group in spec.compiler_coverage_groups
        for witness in group.witnesses
    } == {"warp"}
    assert not [key for key in spec._flat_fields() if key.startswith("cute_fragment")]


def _differ_in_the_query_stride(contiguous: str, fused: str) -> None:
    """``fused``, a render for the queries of ``fused_projection_query``, is
    ``contiguous`` (the same config for contiguous queries) but in the
    lines that address q, which read its token stride: 12288 bytes (48
    heads of 128 elements) for 8192 (32).  The output, laid out densely
    like contiguous queries, is addressed as before."""
    (base,) = re.findall(r"(\w+) = q\.iterator\.toint\(\)", contiguous)
    before, after = contiguous.splitlines(), fused.splitlines()
    assert len(before) == len(after)
    changed = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    assert changed
    for old, new in changed:
        assert base in old and new == old.replace(" * 8192", " * 12288")


def test_queries_of_a_fused_projection() -> None:
    # The queries as a view of a fused query-key-value projection: a token
    # stride of 48 heads, not 32.  ``out = torch.empty_like(q)`` lays the
    # output out densely in q's order at every launch, so the owner lowers
    # the example in both modes.  The binding keys q's strides: it serves
    # the bucket's sizes, and a contiguous q binds apart.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    kernel = module.paged_attention_kernel
    batches = (
        fused_projection_query(paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS), 8),
        fused_projection_query(paged_batch([1] * 3, [100, 3, 17], **_HEADS), 8),
        paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS),
    )
    assert batches[0][0].stride() == (6144, 128, 1)
    kernel.reset()
    try:
        with (
            cpu_target(),
            patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False),
        ):
            fused, other, contiguous = [
                kernel.bind(kernel_arguments(module, args)) for args in batches
            ]
    finally:
        kernel.reset()
    assert other is fused and contiguous is not fused
    for bound in (fused, contiguous):
        assert bound._cache_managed
        assert cute_env_state(bound.env).runtime_owner_only
        assert bound.config_spec.cute_mma_dag_facts is not None
        q_source = bound.env.tensor_input_source(bound.fake_args[0])
        assert q_source is not None
        assert {
            TensorPropertySource(q_source, TensorProperty.STRIDE, dim)
            for dim in range(3)
        } <= bound.env.specialized_strides
    config = helion.Config(block_sizes=[1, 4, 4], cute_mma_dag="warp")
    with cpu_target():
        _differ_in_the_query_stride(contiguous.to_code(config), fused.to_code(config))


def test_queries_of_a_fused_projection_in_tensor_memory() -> None:
    # The tensor-memory mode's tensor map of q takes its strides at the
    # launch: only q's (unused) base differs.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    mixed = fused_projection_query(paged_batch([1, 5, 40], [40, 37, 200], **_HEADS), 8)
    bound = _bind(module, mixed)
    config = helion.Config(block_sizes=[32, 4, 4], cute_mma_dag="tcgen05")
    with cpu_target():
        _differ_in_the_query_stride(_bound().to_code(config), bound.to_code(config))


def test_query_layouts_the_owner_declines() -> None:
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    q = args[0]
    assert isinstance(q, torch.Tensor)
    # A token stride of 4100 elements is no whole number of 16-byte packets.
    padded = torch.zeros(q.size(0), 4100, dtype=q.dtype)[:, :4096].view(q.shape)
    assert _bind(module, (padded, *args[1:])).config_spec.cute_mma_dag_facts is None
    # Heads ahead of tokens: the output, laid out like q, has a head stride
    # of a runtime number of tokens, which no binding of the bucket fixes.
    heads_first = q.transpose(0, 1).contiguous().transpose(0, 1)
    bound = _bind(module, (heads_first, *args[1:]))
    assert bound.config_spec.cute_mma_dag_facts is None
    # The same queries for every token (a token stride of 0): q's strides
    # do not order its dims, and ``empty_like`` keeps the contiguous order.
    expanded = q[:1].expand(q.shape)
    bound = _bind(module, (expanded, *args[1:]))
    assert bound.config_spec.cute_mma_dag_facts is None


# The kernel's allocation of its output (the reference allocates one too),
# and host code in its place: each with the output's layout at a launch for
# the queries of a fused projection, which the owner must address, or None
# where it declines.
_OUT = "    out = torch.empty_like(q)\n"
_KERNEL_OUT = "== value_cache.size(3)\n\n" + _OUT
_OUT_FORMS: dict[str, tuple[str, Callable[[torch.Tensor], torch.Tensor] | None]] = {
    # Views that keep the allocation's layout, a second allocation, another
    # dtype: the layout ``empty_like`` gives the queries.
    "slice": ("    out = torch.empty_like(q)[:]\n", lambda q: torch.empty_like(q)[:]),
    "view": (
        "    out = torch.empty_like(q).view(q.shape)\n",
        lambda q: torch.empty_like(q).view(q.shape),
    ),
    "transposed_back": (
        "    out = torch.empty_like(q).transpose(0, 1).transpose(0, 1)\n",
        lambda q: torch.empty_like(q).transpose(0, 1).transpose(0, 1),
    ),
    "second_allocation": (_OUT + _OUT, torch.empty_like),
    "float32": (
        "    out = torch.empty_like(q, dtype=torch.float32)\n",
        lambda q: torch.empty_like(q, dtype=torch.float32),
    ),
    # A fresh tensor of q's sizes: contiguous whatever q's layout.
    "new_empty": ("    out = q.new_empty(q.shape)\n", lambda q: q.new_empty(q.shape)),
    # The allocation relaid, its heads inside its columns; and the
    # allocation transposed and back in place, reshaped or made contiguous
    # (the allocation itself at a launch), to which the trace gives strides
    # of their own (the in-place transposes, sizes too), not the strides
    # recorded for the allocation.
    "relaid": (
        (
            "    out = torch.empty_like(q).as_strided(\n"
            "        q.shape, (num_heads * head_dim, 1, num_heads)\n"
            "    )\n"
        ),
        None,
    ),
    "transposed_in_place": (
        _OUT + "    out.transpose_(0, 1)\n    out.transpose_(0, 1)\n",
        None,
    ),
    "reshape": ("    out = torch.empty_like(q).reshape(q.shape)\n", None),
    "contiguous": ("    out = torch.empty_like(q).contiguous()\n", None),
    # An ``empty_like`` of a tensor that is not an input, whose layout no
    # binding keys; ``zeros_like``, of which no record is kept.
    "of_the_output": (_OUT + "    out = torch.empty_like(out)\n", None),
    "of_a_view_of_q": ("    out = torch.empty_like(q[:, :, :])\n", None),
    "zeros_like": ("    out = torch.zeros_like(q)\n", None),
}


# One case per form, each binding its own variant of the example.
@pytest.mark.parametrize("form", list(_OUT_FORMS))
def test_output_forms_for_the_queries_of_a_fused_projection(
    tmp_path: Path, form: str
) -> None:
    allocation, layout = _OUT_FORMS[form]
    module = example_variant(
        tmp_path, f"out_{form}", (_KERNEL_OUT, _KERNEL_OUT.replace(_OUT, allocation))
    )
    args = fused_projection_query(paged_batch([1, 5, 40], [40, 37, 200], **_HEADS), 8)
    q = args[0]
    assert isinstance(q, torch.Tensor) and q.stride() == (6144, 128, 1)
    bound = _bind(module, args)
    if layout is None:
        assert bound.config_spec.cute_mma_dag_facts is None
        return
    assert bound.config_spec.cute_mma_dag_facts is not None
    (store,) = _program(bound, [4, 2, 2]).stores
    assert store.access.name == "out"
    assert store.access.strides == layout(q).stride() == (4096, 128, 1)


def test_output_memory_format_is_no_host_value(tmp_path: Path) -> None:
    # ``empty_like_template`` takes an allocation to keep its template's
    # layout (preserve format): host code cannot name another format.
    allocation = "    out = torch.empty_like(q, memory_format=torch.preserve_format)\n"
    module = example_variant(
        tmp_path,
        "out_memory_format",
        (_KERNEL_OUT, _KERNEL_OUT.replace(_OUT, allocation)),
    )
    with pytest.raises(helion.exc.UnsupportedPythonType, match="memory_format"):
        _bind(module)


# A helper of the example's module that relays a tensor of fewer than four
# tokens, its heads inside its columns: a call the trace cannot see into.
_HELPER_ANCHOR = "def _next_power_of_2(n: int) -> int:"
_RELAY = (
    "def _relay(t: torch.Tensor) -> None:\n"
    "    if t.size(0) < 4:\n"
    "        t.as_strided_(t.shape, (4096, 1, 32))\n\n\n"
)


def test_an_opaque_host_call_voids_the_output_layout(tmp_path: Path) -> None:
    # The helper called on the allocation: traced at four tokens it leaves
    # ``out`` as it is, but a call of three tokens, which the binding of
    # the bucket serves, relays it.  The call voids the allocation's
    # provenance, as it voids a contiguous q's exact output layout, so the
    # owner derives no layout of ``out`` and declines.
    module = example_variant(
        tmp_path,
        "out_opaque_call",
        (_HELPER_ANCHOR, _RELAY + _HELPER_ANCHOR),
        (_KERNEL_OUT, _KERNEL_OUT + "    _relay(out)\n"),
    )
    args = fused_projection_query(paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS), 8)
    assert _bind(module, args).config_spec.cute_mma_dag_facts is None


def test_allocated_strides_are_those_of_empty_like() -> None:
    # ``_Matcher.allocated_stride`` on constructed facts: ``empty_like`` of
    # a template ``x`` whose keyed strides are these numbers.  It derives
    # ``torch.empty_like(x)``'s stride in every dim of more than one
    # element, or derives none (None: ``baked_stride`` then reads the
    # stride as any other runtime stride); it derives the strides that
    # order the dims (pairwise distinct and positive).  Tied or zero
    # strides do not:
    # ``empty_like`` lays sizes (3, 1, 3) at strides (2, 4, 2) out at
    # (3, 9, 1), dim 2 inside dim 0, and an expanded ``x`` of sizes (2, 2)
    # at strides (0, 1) at (2, 1).  (A tensor without elements has no
    # address to read.)
    class _Facts:
        def __init__(self, template: torch.Tensor) -> None:
            self.template = template

        def empty_like_template(self, tensor: torch.Tensor) -> torch.Tensor:
            return self.template

        def tensor_input_source(self, tensor: torch.Tensor) -> object:
            return "x"

        def tensor_has_runtime_layout(self, tensor: torch.Tensor) -> bool:
            return False

        def known_stride(self, tensor: torch.Tensor, dim: int) -> int:
            return tensor.stride(dim)

    storage = torch.empty(64)
    for rank in (1, 2, 3):
        for sizes in itertools.product((1, 2, 3), repeat=rank):
            for strides in itertools.product((0, 1, 2, 3, 7), repeat=rank):
                x = storage.as_strided(sizes, strides)
                matcher = dag._Matcher(())
                matcher.env = cast("CompileEnvironment", _Facts(x))
                derived = [matcher.allocated_stride(x, d) for d in range(rank)]
                if min(strides) == 0 or len(set(strides)) < rank:
                    assert derived == [None] * rank, (sizes, strides)
                    continue
                assert None not in derived, (sizes, strides)
                expected = torch.empty_like(x).stride()
                wide = [d for d in range(rank) if sizes[d] > 1]
                assert [derived[d] for d in wide] == [expected[d] for d in wide], (
                    sizes,
                    strides,
                )


def test_fragment_knobs_cover_no_owner_only_program() -> None:
    # With static shapes the binding keys every input size and ``off``
    # stays a value configs can name, but the computed-fragment knobs, the
    # ordinary lowering's, are no coordinates of the search: their coverage
    # witnesses would be configs with the mode off at the default tiles,
    # which the ordinary lowering refuses for the folded rows.  (At these
    # static sizes no tile of the owner's seed ladders or repairs fits its
    # register and shared-memory budgets: it lowers no config, and ``off``
    # leads the mode domain and is the only mode the search samples.)
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    static = helion.kernel(
        module.paged_attention_kernel.fn,
        static_shapes=True,
        index_dtype=torch.int64,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    with cpu_target():
        bound = cpu_bind(static, kernel_arguments(module, args))
    spec = bound.config_spec
    assert not cute_env_state(bound.env).runtime_owner_only
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    assert not [key for key in spec._flat_fields() if key.startswith("cute_fragment")]
    assert not [
        group
        for group in spec.compiler_coverage_groups
        if group.key.startswith("cute_fragment")
    ]


def test_off_is_no_value_of_a_runtime_owner_binding() -> None:
    bound = _bound()
    with pytest.raises(helion.exc.InvalidConfig, match="must be one of"):
        _normalized(block_sizes=[4, 2, 2], cute_mma_dag="off")
    # Where no tile near a config's runs the program in either mode (eight
    # tokens are 32 rows, no tensor-memory tile), the config takes the
    # binding's first config the owner lowers, the warp repair of the
    # default request, rather than the ordinary lowering.
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    config = dict(helion.Config(block_sizes=[8, 4, 4], cute_mma_dag="tcgen05"))
    with cpu_target(), bound.env:
        assert facts.witness == ("warp", *dag.mma_dag_repair(facts, {}, None, None))
        with patch.object(dag, "mma_dag_repair", return_value=None):
            spec.normalize(config, _fix_invalid=True)
    witness = facts.witness
    assert config["cute_mma_dag"] == "warp"
    assert (config["cute_mma_dag_warps"], config["cute_mma_dag_stages"]) == (
        witness.warps,
        witness.stages,
    )
    # Its tiles too, not the request's: the size the witness names for
    # every configured block, at which it was admitted.  The result
    # normalizes to itself.
    blocks = [block for block, _low, _high in facts.configured_ranges]
    assert blocks == [0, 1, 2]
    assert config["block_sizes"] == [witness.sizes[block] for block in blocks]
    with cpu_target(), bound.env:
        assert dict(spec.normalized_config(config)) == config
    # A tensor-memory request that no tensor-memory tile repairs takes the
    # warp repair near it first, not the witness.
    repair = dag.mma_dag_repair

    def no_tensor_memory_repair(
        facts: dag.CuteMmaDagFacts,
        sizes: object,
        warps: object,
        stages: object,
        mode: str = dag.MMA_DAG_WARP,
    ) -> object:
        if mode == dag.MMA_DAG_TCGEN05:
            return None
        return repair(facts, sizes, warps, stages, mode)

    config = dict(
        helion.Config(
            block_sizes=[1, 1, 4],
            cute_mma_dag="tcgen05",
            cute_mma_dag_warps=8,
            cute_mma_dag_stages=4,
        )
    )
    with (
        cpu_target(),
        bound.env,
        patch.object(dag, "mma_dag_repair", no_tensor_memory_repair),
    ):
        spec.normalize(config, _fix_invalid=True)
    assert (config["cute_mma_dag"], config["block_sizes"]) == ("warp", [1, 1, 4])
    # The reference is the owner at the smallest tiles of its seed ladder,
    # with the warps and stages that run them, where some do: not the
    # witness's.
    with cpu_target(), bound.env:
        reference = dict(spec.autotune_reference_config())
        knobs = dag.mma_dag_owner_knobs(
            facts,
            {block: reference["block_sizes"][block] for block in blocks},
            None,
            None,
        )
    assert knobs is not None and knobs != (witness.warps, witness.stages)
    assert (
        reference["cute_mma_dag_warps"],
        reference["cute_mma_dag_stages"],
    ) == knobs


def test_trial_match_decides_the_runtime_owner_binding() -> None:
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    # A trial that does not find the owner keeps the keys of the ordinary
    # lowering and its mode.
    with patch.object(ir_passes, "_runtime_owner_program", return_value=False):
        bound = _bind(module)
    assert not cute_env_state(bound.env).runtime_owner_only
    assert "input_tensor_metadata" in bound.env.compiler_fact_specialization_facts
    assert bound.config_spec.cute_mma_dag is not None
    assert "off" in bound.config_spec.cute_mma_dag.choices
    # One that finds it where the heuristic's match does not is an error:
    # the binding's key would lack what the ordinary lowering reads.

    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(out.size()):
            out[tile] = x[tile] + y[tile]
        return out

    kernel = helion.kernel(add, backend="cute", static_shapes=False)
    x = torch.randn(64, 64)
    with (
        patch.object(ir_passes, "_runtime_owner_program", return_value=True),
        cpu_target(),
        pytest.raises(helion.exc.InternalError, match="trial match"),
    ):
        cpu_bind(kernel, (x, x))


def _shifted(args: tuple[object, ...], index: int, elements: int) -> tuple[object, ...]:
    """``args`` with a copy of input ``index``, at its strides, whose
    storage starts ``elements`` elements into an allocation."""
    tensor = args[index]
    assert isinstance(tensor, torch.Tensor)
    span = tensor.untyped_storage().nbytes() // tensor.element_size()
    flat = torch.zeros(elements + span, dtype=tensor.dtype)
    shifted = flat.as_strided(
        tensor.shape, tensor.stride(), elements + tensor.storage_offset()
    )
    shifted.copy_(tensor)
    return (*args[:index], shifted, *args[index + 1 :])


# q's folded rows and the key pages are tiles the owner stages by 16-byte
# packets or boxes only; a base 2 bytes off a 16-byte boundary cannot be
# staged so, one 16 bytes off can.
_BASES = {
    "query 2 bytes off": (0, 1, False),
    "keys 2 bytes off": (1, 1, False),
    "query 16 bytes off": (0, 8, True),
}


@pytest.mark.parametrize("bases", sorted(_BASES))
def test_a_runtime_owner_binding_needs_bases_the_owner_can_stage(bases: str) -> None:
    # The owner refuses every config whose folded tile it cannot stage, a
    # property of the binding's keyed base residues that the trial reads:
    # such a binding is no runtime-owner binding and keeps the size
    # residues and the exact metadata, and ``off`` leads its mode domain:
    # a config that names tiles alone takes the ordinary lowering, which
    # runs at the smallest tile, as it does without the owner.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    index, elements, owner = _BASES[bases]
    args = _shifted(paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS), index, elements)
    bound = _bind(module, args)
    env = bound.env
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only
    assert facts.declined_folded_tiles is not owner
    assert cute_env_state(env).runtime_owner_only is owner
    assert spec.cute_mma_dag is not None
    if owner:
        assert spec.cute_mma_dag.choices == ("warp", "tcgen05")
        assert (
            _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY in env.runtime_input_specializations
        )
        return
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    assert spec.cute_mma_dag.search_choices == ("off",)
    assert (
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        in env.runtime_input_specializations
    )
    assert "input_tensor_metadata" in env.compiler_fact_specialization_facts
    config = helion.Config(block_sizes=[1, 1, 1])
    assert spec.normalized_config(config)["cute_mma_dag"] == "off"
    # The reference config, the default and the one seed are that lowering
    # at the smallest tiles; no seed of the owner's modes is planted or
    # promoted.
    _assert_ordinary_default_and_seed(bound)
    with cpu_target():
        assert "_helion_mma_dag" not in bound.to_code(config)
        # The owner's modes refuse the base at code generation.
        with pytest.raises(helion.exc.BackendUnsupported, match="16-byte aligned"):
            bound.to_code(helion.Config(block_sizes=[1, 1, 1], cute_mma_dag="warp"))
    # A trial that claimed such a binding is contradicted by the heuristic's
    # facts.
    with (
        patch.object(ir_passes, "_runtime_owner_program", return_value=True),
        pytest.raises(helion.exc.InternalError, match="trial match"),
    ):
        _bind(module, args)


def test_queries_of_a_fused_projection_at_a_base_the_owner_cannot_stage() -> None:
    # A projection 2 bytes into its allocation: the owner cannot stage the
    # query rows, so the binding is no runtime-owner binding and ``off``
    # leads its mode domain.  A config that names tiles alone takes the
    # ordinary lowering, which runs at the smallest tile, as it did when
    # the owner declined the queries of a fused projection.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS)
    bound = _bind(module, _shifted(fused_projection_query(args, 8), 0, 1))
    assert not cute_env_state(bound.env).runtime_owner_only
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    config = helion.Config(block_sizes=[1, 1, 1])
    assert spec.normalized_config(config)["cute_mma_dag"] == "off"
    with cpu_target():
        assert "_helion_mma_dag" not in bound.to_code(config)


def _column_strided_query(args: tuple[object, ...]) -> tuple[object, ...]:
    """``args`` with the query a view of every other column of a wider
    tensor: a tile's columns are not contiguous, and the MMA dataflow owner
    declines it."""
    q = args[0]
    assert isinstance(q, torch.Tensor)
    wide = torch.randn(q.size(0), q.size(1), 2 * q.size(2), dtype=q.dtype)
    wide[:, :, ::2] = q
    return (wide[:, :, ::2], *args[1:])


# The calls of one bucket, in two orders: the contiguous layout the owner
# lowers, another size of it (a pool of 44 pages for 12, a table of 144
# entries for 16: the same size residues), and a query whose columns are
# strided, which the owner declines.
_BUCKET_ORDERS = {
    "declined first": (
        "strided",
        "contiguous",
        "strided",
        "contiguous",
        "strided",
        "resized",
    ),
    "declined late": (
        "contiguous",
        "resized",
        "strided",
        "contiguous",
        "strided",
        "resized",
    ),
}


@pytest.mark.parametrize("order", sorted(_BUCKET_ORDERS))
def test_declined_and_lowered_layouts_of_a_bucket_keep_their_bindings(
    order: str,
) -> None:
    # The owner declines the strided query and lowers the contiguous one:
    # the two bindings key the two forms of the vector-alignment key, both
    # optional in the signature's schema, so in either order both are
    # cache-managed and an identical call reuses its binding.  The declined
    # binding's ordinary lowering reads the exact input metadata, which it
    # publishes to the signature's schema (``input_tensor_metadata``): from
    # then on every binding of the signature is keyed by it, so each size
    # of the lowered layout binds apart, as without the owner.  A binding
    # that extends the schema takes the signature's earlier bindings out of
    # the cache: the declined binding binds once more after the lowered one
    # comes, and every size the runtime-owner binding served before the
    # declined one came binds once more.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    kernel = module.paged_attention_kernel
    contiguous = paged_batch([1] * 4, [40, 37, 20, 50], **_HEADS)
    batches = {
        "contiguous": contiguous,
        "resized": paged_batch([1] * 4, [40, 37, 20, 576], **_HEADS),
        "strided": _column_strided_query(contiguous),
    }
    kernel.reset()
    try:
        with (
            cpu_target(),
            patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False),
        ):
            bounds = [
                kernel.bind(kernel_arguments(module, batches[name]))
                for name in _BUCKET_ORDERS[order]
            ]
        warned = set(kernel._warned_uncovered_specializations)
        keys = {id(bound): key for key, bound in kernel._bound_kernels.items()}
        seed_facts = {
            extractor.fact
            for extractor in kernel._compiler_seed_specialize_extra[
                bounds[0]._base_spec_key
            ]
        }
    finally:
        kernel.reset()
    assert not warned
    assert all(
        bound._cache_managed and not bound.env.requires_fresh_binding
        for bound in bounds
    )
    if order == "declined first":
        assert bounds[2] is not bounds[0]
        assert bounds[3] is bounds[1]
        assert bounds[4] is bounds[2]
        declined, lowered = bounds[2], bounds[1]
    else:
        # One binding serves both sizes until the declined layout comes;
        # then each binds once more, apart.
        assert bounds[1] is bounds[0]
        assert bounds[3] is not bounds[0]
        assert bounds[4] is bounds[2]
        declined, lowered = bounds[2], bounds[3]
    vec_keys = {
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
        _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY,
    }
    assert not cute_env_state(declined.env).runtime_owner_only
    assert vec_keys & set(declined.env.runtime_input_specializations) == {
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
    }
    assert cute_env_state(lowered.env).runtime_owner_only
    assert vec_keys & set(lowered.env.runtime_input_specializations) == {
        _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
    }
    # Each binding's snapshot holds the results of its own form, which its
    # code reads, and not the other's.
    for bound, key in (
        (declined, _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY),
        (lowered, _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY),
    ):
        assert vec_keys & set(bound.env.bound_runtime_input_specialization_results) == {
            key
        }
    # The other size binds apart from the lowered binding, keyed by the
    # exact metadata alone.
    resized_bound = bounds[5]
    assert "input_tensor_metadata" in seed_facts
    assert resized_bound is not lowered and resized_bound is not bounds[0]
    assert cute_env_state(resized_bound.env).runtime_owner_only
    lowered_key, resized_key = keys[id(lowered)], keys[id(resized_bound)]
    assert lowered_key.specialization_key == resized_key.specialization_key
    assert lowered_key.extra_results == resized_key.extra_results
    assert lowered_key.compiler_seed_results != resized_key.compiler_seed_results


def _assert_ordinary_default_and_seed(bound: BoundKernel[object]) -> None:
    """``bound`` is a binding the owner lowers no config of: its reference
    config and its default are the ordinary lowering at the smallest tiles,
    which is its one compiler seed, and no seed is promoted."""
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and not dag.mma_dag_lowers_some_config(facts)
    smallest = helion.Config(block_sizes=[1, 1, 1], cute_mma_dag="off")
    assert spec.compiler_default_config is None
    assert spec.compiler_seed_configs == [smallest]
    with cpu_target(), bound.env:
        default = spec.default_config()
        assert default == spec.autotune_reference_config()
        assert default["block_sizes"] == [1, 1, 1]
        assert spec.normalized_config(default)["cute_mma_dag"] == "off"


# 12 query heads over 4 KV heads: a head group of three query rows a token.
_GROUP_OF_THREE = {"num_heads": 12, "num_kv_heads": 4, "head_dim": 128}
_GROUP_BATCHES = {
    "decode": ([1] * 4, [40, 37, 20, 50]),
    "prefill": ([40, 33], [100, 200]),
}


def _refusing_head_groups(
    facts: dag.CuteMmaDagFacts, *args: object, **kwargs: object
) -> object:
    """The owner's admission with every head group that is no power of two
    refused: an admission that takes no tile of such a program."""
    for axis in facts.axes:
        if axis.fixed and axis.fixed & (axis.fixed - 1):
            return dag.Reason(
                f"block size {axis.fixed} of tile axis {axis.block_id} must be a "
                "power of two"
            )
    return _ADMISSION(facts, *args, **kwargs)


_ADMISSION = dag.mma_dag_config_reason


@pytest.mark.parametrize("batch", sorted(_GROUP_BATCHES))
def test_a_program_no_owner_tile_admits_keeps_the_ordinary_lowering(
    batch: str,
) -> None:
    # Where the owner's admission takes no tile of either mode (here: an
    # admission that refuses the head group of three rows), the binding is
    # no runtime-owner binding.  It keeps the size residues, the exact
    # metadata and ``off``, which leads its mode domain, so a config that
    # names tiles alone takes the ordinary lowering, as does the default,
    # which runs at the smallest tiles.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch(*_GROUP_BATCHES[batch], **_GROUP_OF_THREE)
    with patch.object(dag, "mma_dag_config_reason", _refusing_head_groups):
        bound = _bind(module, args)
        env = bound.env
        spec = bound.config_spec
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.owner_only
        assert not facts.declined_folded_tiles
        assert not cute_env_state(env).runtime_owner_only
        assert (
            _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
            in env.runtime_input_specializations
        )
        assert "input_tensor_metadata" in env.compiler_fact_specialization_facts
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        assert spec.cute_mma_dag.search_choices == ("off",)
        _assert_ordinary_default_and_seed(bound)
        with cpu_target():
            assert "_helion_mma_dag" not in bound.to_code(spec.default_config())
        with cpu_target(), env:
            for config in (
                helion.Config(block_sizes=[1, 1, 1]),
                helion.Config(block_sizes=[1, 1, 1], cute_mma_dag="off"),
            ):
                assert spec.normalized_config(config)["cute_mma_dag"] == "off"
            # A config that names an owner mode is refused by its admission.
            with pytest.raises(helion.exc.InvalidConfig, match="power of two"):
                spec.normalized_config(
                    helion.Config(block_sizes=[1, 1, 1], cute_mma_dag="warp")
                )
        # A trial that claimed such a binding is contradicted by the
        # heuristic's facts.
        with (
            patch.object(ir_passes, "_runtime_owner_program", return_value=True),
            pytest.raises(helion.exc.InternalError, match="trial match"),
        ):
            _bind(module, args)


# Heads whose runtime-owner binding no warp repair runs.  The warp repair
# only shrinks a tile: at head dim 512, 32 query heads over one KV head at
# one page a loop are a 32x16 fragment that eight warps cannot tile and four
# cannot hold in registers, and the first seed of the warp ladder (two
# pages at eight warps) is the witness; 128 query heads over one KV head
# have no warp tile at all, and the tensor-memory repair's is.
_NO_WARP_REPAIR = {
    "head dim 512": {"num_heads": 32, "num_kv_heads": 1, "head_dim": 512},
    "128 heads over one": {"num_heads": 128, "num_kv_heads": 1, "head_dim": 256},
}


@pytest.mark.parametrize("heads", sorted(_NO_WARP_REPAIR))
def test_a_runtime_owner_binding_no_warp_repair_runs(heads: str) -> None:
    # Without ``off`` a config no repair runs takes the binding's first
    # config the owner lowers: the default request (the warp mode at the
    # default tiles, four warps and four stages) normalizes to it, and so
    # does the reference where no warps or stages run the smallest tiles.
    # The seed planner plants its seeds over that default and its first
    # seed is promoted, as for the binding over the ordinary keys.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1] * 4, [40, 37, 20, 50], **_NO_WARP_REPAIR[heads])
    bound = _bind(module, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    assert cute_env_state(bound.env).runtime_owner_only
    assert spec.cute_mma_dag is not None and "off" not in spec.cute_mma_dag.choices
    with cpu_target(), bound.env:
        assert dag.mma_dag_repair(facts, {}, None, None) is None
        tensor = dag.mma_dag_repair(facts, {}, None, None, dag.MMA_DAG_TCGEN05)
        if heads == "head dim 512":
            assert tensor is None
            assert facts.witness == ("warp", *dag.mma_dag_seed_configs(facts)[0])
        else:
            assert not dag.mma_dag_seed_configs(facts)
            assert tensor is not None and facts.witness == ("tcgen05", *tensor)
        witness = facts.witness
        seeds = spec.compiler_seed_configs
        assert seeds and spec.compiler_default_config == seeds[0]
        default = spec.default_config()
        assert default["cute_mma_dag"] == seeds[0]["cute_mma_dag"]
        assert default["block_sizes"] == seeds[0]["block_sizes"]
        request = dict(
            helion.Config(
                block_sizes=[1, 16, 16],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=4,
            )
        )
        spec.normalize(request, _fix_invalid=True)
        reference = dict(spec.autotune_reference_config())
        for config in (request, reference):
            assert config["cute_mma_dag"] == witness.mode
            assert (config["cute_mma_dag_warps"], config["cute_mma_dag_stages"]) == (
                witness.warps,
                witness.stages,
            )
        # The request takes the witness's tiles as well: the size it names
        # for every configured block, which it was admitted at.  The result
        # normalizes to itself.
        assert request["block_sizes"] == [witness.sizes[b] for b in (0, 1, 2)]
        for config in (request, reference):
            assert dict(spec.normalized_config(config)) == config
        if heads == "head dim 512":
            # No warps or stages run the smallest tiles: the reference is the
            # ladder's seed, configured blocks included.
            assert reference["block_sizes"] == [witness.sizes[b] for b in (0, 1, 2)]
    if heads == "128 heads over one":
        # Without the tensor-memory repair a seed of that mode's ladder is
        # the witness.
        with patch(
            "helion._compiler.cute.cute_mma_dag_tcgen05.tcgen05_repair",
            return_value=None,
        ):
            bound = _bind(module, args)
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.witness is not None
        assert cute_env_state(bound.env).runtime_owner_only
        witness = facts.witness
        assert witness.mode == "tcgen05"
        with cpu_target(), bound.env:
            assert (
                dag.mma_dag_config_reason(
                    facts, witness.sizes, witness.warps, witness.stages, "tcgen05"
                )
                is None
            )


@pytest.mark.parametrize("heads", sorted(_NO_WARP_REPAIR))
def test_the_witness_fallback_sizes_the_query_block_too(heads: str) -> None:
    # A prefill bucket, whose query block the config sizes (at decode it is
    # one token): the fallback gives every configured block the size the
    # witness names, the query block included.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([40, 33], [100, 200], **_NO_WARP_REPAIR[heads])
    bound = _bind(module, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    with cpu_target(), bound.env:
        witness = facts.witness
        assert witness is not None
        lows = {block: low for block, low, _high in facts.configured_ranges}
        assert lows[0] == 1 and spec.block_sizes.block_id_lookup(0).max_size > 1
        request = dict(
            helion.Config(
                block_sizes=[32, 16, 16],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=4,
            )
        )
        with patch.object(dag, "mma_dag_repair", return_value=None):
            spec.normalize(request, _fix_invalid=True)
        assert request["cute_mma_dag"] == witness.mode
        assert request["block_sizes"] == [witness.sizes[b] for b in (0, 1, 2)]
        assert dict(spec.normalized_config(request)) == request


def test_a_tensor_memory_witness_needs_folded_tiles_its_planner_takes(
    tmp_path: Path,
) -> None:
    # A query scaled after its flatten is a folded tile with row limits
    # that a pointwise pass rewrites: the tensor-memory planner declines
    # every config of it, so the program has no tensor-memory mode
    # (``tcgen05_facts``) and no tensor-memory repair is a witness.  With
    # 128 query heads over one KV head, where no warp tile runs, the owner
    # then lowers no config: the binding keeps the ordinary keys and
    # ``off``.
    module = example_variant(tmp_path, "scaled_query", _SCALED_QUERY)
    args = paged_batch(
        [1] * 4, [40, 37, 20, 50], **_NO_WARP_REPAIR["128 heads over one"]
    )
    bound = _bind(module, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only and facts.tcgen05 is None
    with cpu_target(), bound.env:
        assert dag.mma_dag_repair(facts, {}, None, None, dag.MMA_DAG_TCGEN05) is None
    assert facts.witness is None
    assert not cute_env_state(bound.env).runtime_owner_only
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp")
    _assert_ordinary_default_and_seed(bound)


@pytest.mark.parametrize("batch", sorted(_GROUP_BATCHES))
def test_a_folded_pass_the_planner_cannot_address_leaves_no_witness(
    tmp_path: Path, batch: str
) -> None:
    # The query scaled after its flatten at four query heads a KV head: the
    # pass addresses an element of its source by two tile dims, and the
    # query of a head group, [q_block, G, head_dim], has three, so the
    # planner declines every config of it, although the owner's admission
    # takes the warp repair.  The owner lowers no config: the binding keeps
    # the ordinary keys and ``off``.
    module = example_variant(tmp_path, "scaled_group_query", _SCALED_QUERY)
    args = paged_batch(*_GROUP_BATCHES[batch], num_heads=8, num_kv_heads=2, head_dim=64)
    bound = _bind(module, args)
    env = bound.env
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only and facts.tcgen05 is None
    assert facts.declined_folded_tiles
    with cpu_target(), env:
        repaired = dag.mma_dag_repair(facts, {}, None, None)
    assert repaired is not None
    sizes, warps, stages = repaired
    with (
        cpu_target(),
        pytest.raises(helion.exc.BackendUnsupported, match="other than two dims"),
    ):
        bound.to_code(
            helion.Config(
                block_sizes=[sizes.get(block, 1) for block in (0, 1, 2)],
                cute_mma_dag="warp",
                cute_mma_dag_warps=warps,
                cute_mma_dag_stages=stages,
            )
        )
    assert facts.witness is None
    assert not cute_env_state(env).runtime_owner_only
    assert (
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        in env.runtime_input_specializations
    )
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp")
    _assert_ordinary_default_and_seed(bound)


def test_trial_match_leaves_the_keyed_facts_as_it_found_them() -> None:
    # The trial's match keys the strides and sizes its program bakes in, as
    # the heuristic's match does after it; the trial takes them back, with
    # any other shape fact it learned, whether or not that match agrees.
    bound = _bound()
    env = bound.env
    strides = set(env.specialized_strides)
    assert strides
    with cpu_target(), env:
        env.specialized_strides.clear()
        before = env.codegen_facts()
        try:
            assert ir_passes._runtime_owner_program(
                env, bound.host_function, bound.host_function.device_ir
            )
            assert not env.specialized_strides
            assert env.specialized_vars == before.specialized_vars
            assert env.singleton_vars == before.singleton_vars
            assert env.keyed_size_equalities == before.keyed_size_equalities
            assert not env.shape_env.learned_since(before.guards)
        finally:
            env.specialized_strides.update(strides)


def test_a_runtime_owner_binding_proves_no_size_residue() -> None:
    # The binding keys its inputs' base residues, which prove the query's
    # base aligned, and no size residue: a packet's extent proof finds
    # none, and a caller that reads live sizes is refused even where no
    # example input is alive to compare with the bound signature.
    bound = _bound()
    env = bound.env
    q = bound.fake_args[0]
    assert isinstance(q, torch.Tensor)
    with cpu_target(), env:
        assert tensor_has_specialized_base_alignment(env, q, 16)
        assert not tensor_has_specialized_dim_multiple(env, q, 2, 8)
        assert not runtime_tensor_has_specialized_alignment(env, q, 16)


# The example's count of query blocks, and one over specialized sizes.
_LEAD = "    num_q_blocks = q.size(0) // q_block_size + num_seqs\n"
_FIXED_LEAD = (
    "    num_q_blocks = hl.specialize(q.size(0)) // q_block_size"
    " + hl.specialize(num_seqs)\n"
)


def test_an_owner_program_without_a_runtime_extent_keeps_the_ordinary_keys(
    tmp_path: Path,
) -> None:
    # Over specialized sizes the owner's program has no axis of runtime
    # extent, so the trial decides no runtime-owner binding: the binding
    # keeps the size residues and the exact metadata the ordinary lowering
    # reads, and its mode domain keeps ``off``.
    module = example_variant(tmp_path, "fixed_lead", (_LEAD, _FIXED_LEAD))
    bound = _bind(module)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only
    assert not any(axis.dynamic for axis in facts.axes)
    env = bound.env
    assert not cute_env_state(env).runtime_owner_only
    assert (
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        in env.runtime_input_specializations
    )
    assert "input_tensor_metadata" in env.compiler_fact_specialization_facts
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("warp", "tcgen05", "off")
    # The owner lowers configs of it: a trial that claimed the binding is
    # contradicted by the heuristic's facts for want of a runtime extent.
    assert dag.mma_dag_lowers_some_config(facts)
    # With ``off`` in its domain, a config no owner tile repairs falls back
    # to the ordinary lowering, as before, not to the binding's witness.
    witness = facts.witness
    assert witness is not None and witness.mode == "warp"
    config = dict(helion.Config(block_sizes=[8, 4, 4], cute_mma_dag="tcgen05"))
    with (
        cpu_target(),
        bound.env,
        patch.object(dag, "mma_dag_repair", return_value=None),
    ):
        spec.normalize(config, _fix_invalid=True)
    assert config["cute_mma_dag"] == "off"
    assert config["block_sizes"] == [8, 4, 4]
    with (
        patch.object(ir_passes, "_runtime_owner_program", return_value=True),
        pytest.raises(helion.exc.InternalError, match="trial match"),
    ):
        _bind(module)


def test_an_output_layout_not_derived_takes_the_exact_metadata(
    tmp_path: Path,
) -> None:
    # Over specialized sizes the binding keys exact input metadata, so the
    # owner may read a stride at its hint, the output's as well.  Queries
    # whose strides do not order their dims (the same queries for every
    # token, a token stride of 0) give ``allocated_stride`` no layout to
    # derive: the owner takes the output's strides at their hints, as
    # without the derivation, and stores at those eager ``empty_like``
    # gives.
    module = example_variant(tmp_path, "fixed_lead_expanded", (_LEAD, _FIXED_LEAD))
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    q = args[0]
    assert isinstance(q, torch.Tensor)
    expanded = q[:1].expand(q.shape)
    bound = _bind(module, (expanded, *args[1:]))
    assert bound.config_spec.cute_mma_dag_facts is not None
    (store,) = _program(bound, [4, 2, 2]).stores
    assert store.access.strides == torch.empty_like(expanded).stride()
    assert store.access.strides == (4096, 128, 1)


def test_runtime_layouts_in_the_warp_mode() -> None:
    # The warp mode's launcher takes the tensors' layouts at run time, so a
    # call of another size compiles no new wrapper.  The tensor-memory
    # mode's tensor maps take them at run time already, and its wrapper is
    # as it was.
    lines = _source(block_sizes=[4, 2, 2]).splitlines()
    statement = (
        "    _helion_paged_attention_kernel._helion_cute_disable_bake_tensor_shapes"
        " = True"
    )
    assert lines.count(statement) == 1
    assert "_helion_cute_disable_bake_tensor_shapes" not in _source(
        block_sizes=[32, 4, 4]
    )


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
        assert program.guard is not None and program.region_forms
        assert len(program.scalar_reductions) == 1
        assert [loop.step is not None for loop in program.loops] == [True, True]
        # One row axis under every fragment and both softmax vectors: no
        # vector takes the scratch, and a warp without a live row idles.
        assert not regions.region_needs_scratch(program)
        live = regions.region_live_rows(program)
        assert live is not None and live.name == "out"
        loads = {
            (dot.loop, operand.load.name): operand.load
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None
        }
        query, keys = loads[(0, "q")], loads[(1, "key_cache")]
        # The query tile: tokens (four rows each), then the head within the
        # group -- one rank-3 box.  The page tile: one box a page.
        assert query.row_map is not None and keys.row_map is not None
        assert [(part.divisor, part.extent) for part in query.row_map.parts] == [
            (4, 32),
            (1, 4),
        ]
        assert regions.mapped_box(query, _tma_dims(query), 128, 128) == (
            {1: 4, 2: 32},
            ((2, 0), (1, 1)),
            (),
            1,
            128,
        )
        assert keys.row_map.parts[0].table is not None
        # The zero fill past the sequence's length and the loop's tile mask.
        assert len(keys.row_map.limits) == 2
        assert all(loop.step is not None for loop in program.loops)
        assert regions.mapped_box(keys, _tma_dims(keys), 64, 128) == (
            {2: 16},
            ((2, 1),),
            ((3, 0, 1),),
            4,
            16,
        )
        # Rows off the swizzle period of an atom-wide slab have no box.
        assert regions.mapped_box(keys, _tma_dims(keys), 64, 32) is None


@pytest.mark.parametrize(
    ("blocks", "mode"),
    [
        ([32, 4, 4], "tcgen05"),
        ([16, 2, 2], "tcgen05"),
        ([1, 4, 4], "warp"),
        ([4, 2, 2], "warp"),
    ],
)
def test_tile_only_config_takes_the_mode_that_runs_it(
    blocks: list[int], mode: str
) -> None:
    # The example lists configs written for another backend: tiles alone.
    config = _normalized(block_sizes=blocks)
    assert config["cute_mma_dag"] == mode
    if mode == "tcgen05":
        assert config["cute_mma_dag_warps"] == 4
        assert config["cute_mma_dag_stages"] == 2
        assert config["cute_mma_dag_lookahead"] == "on"
    # A named mode is kept.
    assert (
        _normalized(block_sizes=blocks, cute_mma_dag="warp")["cute_mma_dag"] == "warp"
    )


# The example with its query scaled after the flatten: a folded tile with
# row limits, which a pointwise pass rewrites.
_SCALED_QUERY = (
    "qt = qt.flatten(start_dim=0, end_dim=1)\n",
    "qt = qt.flatten(start_dim=0, end_dim=1) * 2.0\n",
)


def test_tensor_memory_refuses_a_folded_tile_whose_limit_a_pass_drops(
    tmp_path: Path,
) -> None:
    # The tensor-memory planner declines every config of the scaled query,
    # whose box the pass would rewrite whole, rows past the limit included:
    # the mode is not admitted.  A config that names tiles alone takes the
    # warp mode, which renders, and the seeds plant no tensor-memory config.
    module = example_variant(tmp_path, "scaled_query", _SCALED_QUERY)
    args = paged_batch([40, 33], [100, 200], num_heads=8, num_kv_heads=8, head_dim=64)
    bound = _bind(module, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is None
    config = helion.Config(block_sizes=[64, 2, 2])
    with cpu_target(), bound.env:
        assert spec.normalized_config(config)["cute_mma_dag"] == "warp"
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    assert all(seed.config["cute_mma_dag"] != "tcgen05" for seed in seeds)
    with cpu_target():
        assert "_helion_mma_dag" in bound.to_code(config)


def test_a_pass_over_a_head_group_query_is_declined(tmp_path: Path) -> None:
    # The scaled query at four queries a KV head: the passes address an
    # element of their source by two tile dims (``tile_coords``), and the
    # query of a head group, [q_block, G, head_dim], has three.  A config
    # that names the warp mode is declined by its planner rather than
    # failing an assertion in code generation.
    module = example_variant(tmp_path, "scaled_group_query", _SCALED_QUERY)
    args = paged_batch([40, 33], [100, 200], num_heads=8, num_kv_heads=2, head_dim=64)
    bound = _bind(module, args)
    config = helion.Config(block_sizes=[16, 2, 2], cute_mma_dag="warp")
    with cpu_target(), bound.env:
        assert bound.config_spec.normalized_config(config)["cute_mma_dag"] == "warp"
    with (
        cpu_target(),
        pytest.raises(helion.exc.BackendUnsupported, match="other than two dims"),
    ):
        bound.to_code(config)


def test_seeds_lead_with_tensor_memory() -> None:
    bound = _bound()
    with cpu_target(), bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    first = dict(seeds[0])
    assert first["block_sizes"] == [32, 4, 4]
    assert first["cute_mma_dag"] == "tcgen05"
    assert first["cute_mma_dag_lookahead"] == "on"
    tensor_tiles = [
        tuple(seed.config["block_sizes"])
        for seed in seeds
        if seed.config["cute_mma_dag"] == "tcgen05"
    ]
    # Both row counts lead the tensor-memory seeds (a prefill batch wants
    # 128 rows, a decode-heavy one 64), and the warp ladder follows.
    assert tensor_tiles[0] == (32, 4, 4) and (16, 4, 4) in tensor_tiles
    assert any(seed.config["cute_mma_dag"] == "warp" for seed in seeds)


def test_tensor_memory_source() -> None:
    source = _source(block_sizes=[32, 4, 4])
    # The query tile is one rank-3 box (64 columns, four heads, 32 tokens)
    # and the stored tile another; each page of a key / value tile is a box
    # of its own whose page coordinate the issuing thread reads from the
    # block table.
    assert "'tma0_dims': [2, 1, 0], 'tma0_box': [64, 4, 32]" in source
    assert "'tma1_dims': [3, 2, 1, 0], 'tma1_box': [64, 1, 16, 1]" in source
    assert "ldg_s32(block_tables_flat.iterator.toint()" in source
    # Two CTAs fit one SM: no vector scratch beside the tiles.
    (smem,) = re.findall(
        r"md_smem = cute\.arch\.alloc_smem\(cutlass\.Uint8, (\d+),", source
    )
    assert int(smem) == 114688
    # The root guard holds the CTA's work between setup and teardown.
    assert "md_guard = " in source and "\n    if md_guard:\n" in source
    # The warps none of whose rows exists skip the epilogue work.
    assert "md_live = " in source
    assert "if md_epi and md_live:" in source and "if md_epi:" not in source
    # The lookahead schedule: the first scores' dot ahead of the full-pages
    # loop (its tiles on a barrier of their own), then one commit an
    # iteration; the boundary loop keeps two.
    assert "md_pre0 = cute.arch.alloc_smem" in source and "md_pre1" not in source
    full, boundary = source.split("for md_i1 in cutlass.range(")
    full = full.split("for md_i in cutlass.range(")[1]
    assert full.count("tcgen05_commit(md_cb") == 1
    assert (
        boundary.split("\n        cute.arch.barrier()\n")[0].count(
            "tcgen05_commit(md_cb"
        )
        == 2
    )
    # The scores' weights stay in registers: the loop stores the rescaled
    # accumulator alone (two 64-column chunks).
    assert full.count("tcgen05_st(") == 2
    # The boundary loop zeroes the page rows at or past the sequence length
    # (one uniform test a tile), and a partial query tile is stored row by
    # row under its limit instead of as a box.
    assert (
        "cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0))"
        in boundary
    )
    assert "md_whole = " in source and "if not md_whole:" in source


def test_issuing_warp_and_few_row_tiles() -> None:
    source = _source(block_sizes=[32, 4, 4])
    # Rows fill the warps in order: the last warp issues, beside the first
    # warp's softmax in a tile of few rows.  Warp 0 is named once, as one of
    # the four issuers of the ring refill.
    assert "if md_warp == 3:" in source
    assert source.count("if md_warp == 0:") == 1
    # The refill of the full-pages loop: the issuing warp expects the bytes
    # and every warp's elected thread issues the boxes of one page (two of
    # the value tile, two of the next iteration's key tile).
    refill = source.split("mbarrier_arrive_expect_tx(md_full0")[-1]
    refill = refill.split("md_rk0 = md_rk0 + 1")[0]
    assert refill.count("cp_async_bulk_tensor_shared_cta_global(") == 16
    for warp in range(4):
        (mine,) = re.findall(
            rf"if md_warp == {warp}:\n((?:\s+(?:_helion|if md_i).*\n)+)", refill
        )
        assert mine.count("cp_async_bulk_tensor_shared_cta_global(") == 4
    # A tile of at most sixteen live rows issues 64-row MMAs (rows 0-15 sit
    # in the same tensor-memory lanes either way).
    assert "md_few = cute.arch.make_warp_uniform(" in source
    assert (
        len(
            re.findall(
                r"md_idesc\d = cutlass\.Int32\(.*m_dim=64.*\) if md_few "
                r"else cutlass\.Int32\(.*m_dim=128",
                source,
            )
        )
        == 4
    )
    # The accumulator's rescale runs only where some live row of the warp
    # has a scale other than 1.0 (both loops).
    assert (
        len(
            re.findall(
                r"if cute\.arch\.vote_any_sync\(md_lrow and md_vv\d+ != "
                r"cutlass\.Float32\(1\.0\)\):",
                source,
            )
        )
        == 2
    )
    # The CTA's flags and trip counts are marked warp-uniform: computed from
    # loads, they would make every branch on them a divergent one.
    for name in ("md_live", "md_guard", "md_whole", "md_trips0", "md_trips1"):
        assert f"{name} = cute.arch.make_warp_uniform(" in source


def test_rank_sum_is_shared_by_the_lanes() -> None:
    # Three sequences (four padded): the lanes past the last element add
    # zero, and one limb pair carries a 32-bit term's partial sums.
    source = _source(block_sizes=[32, 4, 4])
    assert "for md_er in cutlass.range(1):" in source
    assert "md_e = md_e if md_ein else cutlass.Int32(3)" in source
    assert source.count("cute.arch.shuffle_sync_bfly(md_el") == 5 * 3
    assert "md_sum = cutlass.Int64(" in source
    # Forty sequences (64 padded): two rounds of 32 lanes, no partial one.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1] * 40, [40] * 40, **_HEADS)
    with cpu_target():
        bound = cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))
        many = bound.to_code(helion.Config(block_sizes=[1, 4, 4]))
    assert "for md_er in cutlass.range(2):" in many and "md_ein" not in many
    # ... in the warp mode too (the sum is the shared emitter's).
    assert "tcgen05" not in many


def test_root_order_is_kept() -> None:
    # The order of the root grid's dims in the flat program id is the order
    # CTAs start in: the launch keeps a configured one (the KV heads first:
    # the heads of one query tile start together).
    assert _normalized(block_sizes=[32, 4, 4], loop_orders=[[1, 0]])["loop_orders"] == [
        [1, 0]
    ]
    source = _source(block_sizes=[32, 4, 4], loop_orders=[[1, 0]])
    assert (
        "num_blocks_0 = (cutlass.Int64(32) + _BLOCK_SIZE_4 - 1) // _BLOCK_SIZE_4"
        in source
    )
    assert "num_blocks_0 = cutlass.Int64(grid_length)" in _source(
        block_sizes=[32, 4, 4]
    )
    bound = _bound()
    with cpu_target(), bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    # The first seed of each mode again with the heads first, behind it.
    assert "loop_orders" not in seeds[0].config
    assert seeds[1].config["loop_orders"] == [[1, 0]]
    assert {
        key: value for key, value in seeds[1].config.items() if key != "loop_orders"
    } == dict(seeds[0].config)
    warp = [seed for seed in seeds if seed.config["cute_mma_dag"] == "warp"]
    assert warp[1].config["loop_orders"] == [[1, 0]]


def test_tile_mask_of_the_page_loops() -> None:
    # ``hl.arange(pages)`` is the tile of its page loop: Helion masks the
    # slots of a last tile at or past the range's end.  A page tile takes
    # that mask as a row limit over its pages -- the id of a page past the
    # range is not read (the slot may lie past the block table) and its rows
    # are zero -- unless the loop's range is proved to hold whole tiles.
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
    assert regions.pass_limits(keys[1]) == keys[1].row_map.limits[:1]
    source = _source(block_sizes=[32, 4, 4])
    full, boundary = source.split("for md_i1 in cutlass.range(")
    # The boundary loop's tiles take the limit pass for the keys of the
    # sequence's last page: a page that does not exist fetches page 0, and
    # the pass clears every row past either limit.
    assert "ldg_s32_pred(block_tables_flat.iterator.toint()" in boundary
    assert "ldg_s32(block_tables_flat.iterator.toint()" not in boundary
    assert re.search(
        r"md_pg\w* = cutlass\.Int32\(1\) if .* < md_scalar and .* // 16 < md_bound_1 "
        r"else cutlass\.Int32\(0\)",
        boundary,
    )
    assert "- (cutlass.Int32(1) - (" not in source
    # (The tile's last row is its 64th key.)
    passes = re.findall(r"\n +if not \((.* \+ 63 .*)\):\n", boundary)
    assert passes and all(
        "< md_scalar and " in test and test.endswith("< md_bound_1") for test in passes
    )
    # The full-pages loop reads its ids as they are.
    # (... up to the boundary loop's prologue, on its own ring's barriers.)
    loop = full.split("for md_i in cutlass.range(")[1].split("md_full1")[0]
    assert "ldg_s32(block_tables_flat.iterator.toint()" in loop
    assert "ldg_s32_pred(block_tables_flat" not in loop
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
    guarded = source.split("\n    if md_guard:\n")[1]
    for trips in ("md_trips0", "md_trips1"):
        assert (
            f"{trips} = cute.arch.make_warp_uniform(cutlass.Int32(" in source
            and "<= cutlass.Int64(2147483647) else cutlass.Int64(-1)))" in source
        )
        assert source.count(f"if {trips} < 0:") == 1
        (stop,) = re.findall(rf"\n        if {trips} < 0:\n            (.*)\n", guarded)
        assert "trap;" in stop
    # The warp mode stages the boundary loop's tiles under their limits.
    warp = _source(block_sizes=[4, 2, 2])
    assert "ldg_s32_pred(block_tables_flat.iterator.toint()" in warp
    assert "ldg_s32(block_tables_flat.iterator.toint()" in warp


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


def test_partial_full_tiles_keep_the_lookahead(tmp_path: Path) -> None:
    # A full-pages range that is no whole number of tiles (the kernel masks
    # the scores of the slots past it).  Its tiles take the loop's tile mask
    # alone, a limit over whole pages: the boxes apply it (the box of a page
    # past the range sits off the tensor, at coordinate -1, and lands as
    # zeros), no pass runs over the landed tiles and the loop keeps its
    # lookahead schedule.
    bound = _bind(example_variant(tmp_path, "partial", *PARTIAL_FULL_TILES))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.ahead_loops == (0,)
    program = _program(bound, [32, 4, 4])
    keys = next(
        operand.load
        for dot in program.dots
        if dot.loop == 0
        for operand in (dot.a, dot.b)
        if operand.load is not None and operand.load.name == "key_cache"
    )
    assert [(limit.divisor, limit.part) for limit in keys.row_map.limits] == [(16, 0)]
    assert not regions.pass_limits(keys)
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[32, 4, 4]))
    assert "md_pre0 = cute.arch.alloc_smem" in source
    full = source.split("for md_i1 in cutlass.range(")[0]
    loop = full.split("for md_i in cutlass.range(")[1].split("md_full1")[0]
    # (Sixteen boxes a refill: two slabs of four pages of the value tile and
    # of the next iteration's key tile.)
    assert loop.count("ldg_s32_pred(block_tables_flat") == 16
    assert loop.count(") - (cutlass.Int32(1) - ") == 16
    assert "ldg_s32(block_tables_flat" not in loop
    assert not re.findall(r"\n +if not \((.* \+ 63 .*)\):\n", loop)
    # Its trips round up.
    assert (
        "md_tc // _BLOCK_SIZE_2 + (cutlass.Int64(0) if md_tc % _BLOCK_SIZE_2 "
        "== cutlass.Int64(0) else cutlass.Int64(1))"
    ) in source
    # The warp mode stages its tiles a packet at a time under the limit.
    with cpu_target():
        warp = bound.to_code(helion.Config(block_sizes=[4, 2, 2]))
    assert "ldg_s32(block_tables_flat" not in warp


def test_alias_guard_names_the_tables() -> None:
    # The page table and the rank sum's input are read ahead of the stores
    # like every load: the launch refuses an output sharing their storage.
    for blocks in ([32, 4, 4], [4, 2, 2]):
        (plan,) = re.findall(
            r"\{'kind': 'helion_mma_dag_alias', 'tensor_names': \[([^\]]*)\]",
            _source(block_sizes=blocks),
        )
        assert "'block_tables_flat'" in plan and "'cu_seqlens_q'" in plan


def test_forms_without_a_folded_lowering_are_declined(tmp_path: Path) -> None:
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch([1, 5, 40], [40, 37, 200], **_HEADS)
    # A direct store addresses a row by one stride: a folded store on tensor
    # memory goes through its staging tile, whatever the config names ...
    direct = {
        "block_sizes": [32, 4, 4],
        "cute_mma_dag": "tcgen05",
        "cute_mma_dag_store": "direct",
    }
    assert _normalized(**direct)["cute_mma_dag_store"] == "staged"
    # ... also where the knob stages something else (a loop's snapshot).
    spec = _bound().config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.folded_stores and not facts.staging
    snapshot = dataclasses.replace(
        facts, staging=((*facts.frags[0], 2),), staging_frames=(0,)
    )
    with patch.object(spec, "cute_mma_dag_facts", snapshot):
        assert _normalized(**direct)["cute_mma_dag_store"] == "staged"
        assert (
            _normalized(**{**direct, "cute_mma_dag": "warp"})["cute_mma_dag_store"]
            == "direct"
        )
    # Queries one element into their allocation cannot be staged as 16-byte
    # packets, and the synchronous pass has no row map.
    q = args[0]
    backing = torch.empty(q.numel() + 1, dtype=q.dtype)
    shifted = (backing[1:].view(q.shape), *args[1:])
    with cpu_target():
        bound = cpu_bind(
            module.paged_attention_kernel, kernel_arguments(module, shifted)
        )
        with pytest.raises(helion.exc.BackendUnsupported, match="folded operand tile"):
            bound.to_code(helion.Config(block_sizes=[4, 2, 2], cute_mma_dag="warp"))
    # A key cache of six dims has more than a tensor map's five, and the
    # pass the tensor-memory mode gives such a tile addresses a row by one
    # stride: the mode is not offered, and a config naming tiles alone
    # takes the warps.
    six = example_variant(
        tmp_path,
        "six_dims",
        (
            "k = key_cache[page_ids, :, kv_head, :]",
            "k = key_cache[1, 1, page_ids, :, kv_head, :]",
        ),
        ("key_cache.size(", "value_cache.size("),
    )
    stacked = torch.stack([torch.stack([args[1]] * 2)] * 2)
    bound = _bind(six, (args[0], stacked, *args[2:]))
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("warp",)
    with cpu_target(), bound.env:
        config = spec.normalized_config(helion.Config(block_sizes=[32, 4, 4]))
    assert config["cute_mma_dag"] == "warp"
    with cpu_target():
        assert "_helion_mma_dag" in bound.to_code(config)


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
    # On tensor memory the boxes' coordinates along the head select it too.
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[32, 4, 4]))
    assert "tcgen05" in source
    boxes = [
        line
        for line in source.splitlines()
        if "cp_async_bulk_tensor_shared_cta_global(" in line and select in line
    ]
    assert boxes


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
        # The warp mode's rows, and the boxes of tensor memory.
        for blocks, tensor_memory in (([4, 2, 2], False), ([32, 4, 4], True)):
            with cpu_target():
                source = bound.to_code(helion.Config(block_sizes=blocks))
            assert ("tcgen05" in source) == tensor_memory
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
        # No tensor-map box steps along a dim of one element: tiles that
        # take tensor memory over the whole pool take the warp mode there.
        with cpu_target(), bound.env:
            config = bound.config_spec.normalized_config(
                helion.Config(block_sizes=[16, 2, 2])
            )
        assert config["cute_mma_dag"] == ("tcgen05" if indexed else "warp")
        with cpu_target():
            source = bound.to_code(helion.Config(block_sizes=[16, 2, 2]))
        assert ("tcgen05" in source) == indexed


def _tile_only_mode(bound: BoundKernel[object], blocks: list[int]) -> object:
    """The mode a config that names tiles alone takes; its kernel renders."""
    with cpu_target(), bound.env:
        config = bound.config_spec.normalized_config(helion.Config(block_sizes=blocks))
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=blocks))
    assert ("tcgen05" in source) == (config["cute_mma_dag"] == "tcgen05")
    return config["cute_mma_dag"]


def test_boxes_short_of_a_swizzle_period_take_the_warp_mode() -> None:
    # A page of sixteen keys at sixteen-wide bf16 heads is 512 bytes of a
    # key tile, half a swizzle period: no tensor-map box holds a page
    # (``mapped_box``).  A config that names tiles alone takes the warp
    # mode where a tile has several pages (given tensor memory, it failed
    # in the plan), and tensor memory where a tile is one page, one box.
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=32, num_kv_heads=8, head_dim=16
    )
    bound = _bind(module, args)
    assert _tile_only_mode(bound, [32, 4, 4]) == "warp"
    assert _tile_only_mode(bound, [16, 2, 2]) == "warp"
    assert _tile_only_mode(bound, [16, 1, 1]) == "tcgen05"


def test_boxes_of_part_of_a_dim_take_the_warp_mode(tmp_path: Path) -> None:
    # The query tile of this full-pages loop reads its tokens through a
    # table and four heads of 32: each token is a box of four rows of 128
    # bytes, half a swizzle period, whatever the tile.  The rows of a box
    # are the part's own, not its tensor dim's.
    module = example_variant(
        tmp_path,
        "loop_query_boxes",
        (_FULL_BLOCK_N, _FULL_BLOCK_N + _LOOP_QUERY),
        (_FULL_SCORES, _FULL_SCORES.replace("hl.dot(qt, k", "hl.dot(qf, k")),
    )
    bound = _bind(module)
    assert _tile_only_mode(bound, [16, 4, 4]) == "warp"
    assert _tile_only_mode(_bound(), [16, 4, 4]) == "tcgen05"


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


def test_folded_store_through_a_table(tmp_path: Path) -> None:
    # The output's rows go through an index table: each token of a tile is
    # a group of the store's boxes (eight heads, 1024 bytes of the staging
    # tile), whose token coordinate the store thread reads from the table.
    module = example_variant(
        tmp_path,
        "scatter",
        (_STORE, _TABLE_STORE),
    )
    heads = {"num_heads": 64, "num_kv_heads": 8, "head_dim": 64}
    bound = _bind(module, paged_batch([1, 5, 40], [40, 37, 200], **heads))
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[16, 4, 4]))
    assert "'tma3_dims': [2, 1, 0], 'tma3_box': [64, 8, 1]" in source
    boxes = re.findall(
        r"cp_async_bulk_tensor_global_shared_cta\(md_tma3\.get_ptr\(\), "
        r"md_smem \+ \(?(\d+)(?: \+ (\d+)\))?, \[cutlass\.Int32\(0\), "
        r"cutlass\.Int32\(md_a1\), cutlass\.Int32\(_helion_mma_dag\.ldg_s32\("
        r"block_tables_flat\.iterator\.toint\(\) \+ cutlass\.Int64\((\w+)(?: \+ "
        r"(\d+))?\) \* 4\)\)\]\)",
        source,
    )
    assert len(boxes) == 16
    assert [int(at or 0) for _base, at, _slot, _digit in boxes] == [
        1024 * group for group in range(16)
    ]
    assert [int(digit or 0) for _base, _at, _slot, digit in boxes] == list(range(16))


def test_folded_store_without_a_box_keeps_its_packets(tmp_path: Path) -> None:
    # With four heads a group, a token of the scattered output is 512 bytes
    # of the staging tile, half a swizzle period: no tensor-map box holds it
    # (``mapped_box``), and the store keeps its packet drain, whose rows are
    # read from the table.  The operands' boxes are whole, so the tiles stay
    # on tensor memory.
    module = example_variant(tmp_path, "scatter_packets", (_STORE, _TABLE_STORE))
    heads = {"num_heads": 32, "num_kv_heads": 8, "head_dim": 64}
    bound = _bind(module, paged_batch([1, 5, 40], [40, 37, 200], **heads))
    with cpu_target(), bound.env:
        config = bound.config_spec.normalized_config(
            helion.Config(block_sizes=[16, 4, 4])
        )
    assert config["cute_mma_dag"] == "tcgen05"
    with cpu_target():
        source = bound.to_code(helion.Config(block_sizes=[16, 4, 4]))
    # The query, key and value tiles: no map for the output.
    assert "'tma2_dims'" in source and "'tma3_dims'" not in source
    assert "cp_async_bulk_tensor_global_shared_cta(" not in source
    packets = [line for line in source.splitlines() if ".stg_v4_b32(" in line]
    assert packets
    assert all(
        "ldg_s32(block_tables_flat.iterator.toint() + " in line for line in packets
    )


# Head groups that are not a power of two (num_queries_per_kv = num_heads //
# num_kv_heads): 24 query heads over 8 KV heads is a group of three, 40 over
# 8 one of five, 12 over 2 one of six, 28 over 4 one of seven.
_GROUP_HEADS = {3: (12, 4), 5: (20, 4), 6: (12, 2), 7: (28, 4)}
_DECODE_BATCH = ([1, 1, 1, 1], [40, 37, 20, 50])


@functools.cache
def _group_bound(group: int, prefill: bool) -> BoundKernel[object]:
    num_heads, num_kv_heads = _GROUP_HEADS[group]
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    lens = ([1, 5, 40], [40, 37, 200]) if prefill else _DECODE_BATCH
    args = paged_batch(
        *lens, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=128
    )
    with cpu_target():
        return cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))


@pytest.mark.parametrize("prefill", [False, True], ids=["decode", "prefill"])
@pytest.mark.parametrize("group", sorted(_GROUP_HEADS))
def test_head_group_not_a_power_of_two(group: int, prefill: bool) -> None:
    # The head group is a leading tile of G coordinates that every access
    # folds into G * q_block rows; those rows are padded to a power of two,
    # the extra rows dead, so G itself need not be one.  Both modes run it,
    # and its binding is a runtime-owner binding, without ``off``.
    bound = _group_bound(group, prefill)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.owner_only
    (lead,) = [axis for axis in facts.axes if dag.head_group(axis)]
    assert lead.fixed == group
    assert facts.tcgen05 is not None
    assert cute_env_state(bound.env).runtime_owner_only
    fragment = bound.config_spec.cute_mma_dag
    assert fragment is not None
    assert fragment.choices == (dag.MMA_DAG_WARP, dag.MMA_DAG_TCGEN05)
    with cpu_target(), bound.env:
        default = dict(bound.config_spec.default_config())
        assert dict(bound.config_spec.normalized_config(default)) == default
    # A decode bucket's tile is its one token (G rows of a 16-row warp
    # fragment).  A longer bucket's tensor-memory tile is 128 rows: 32
    # tokens of a group of three (96 rows), 16 of the others (80, 96 and
    # 112 rows).  The warp seeds take the q_blocks whose padded rows are
    # tiles of the ladder.
    q_block = cast("list[int]", default["block_sizes"])[0]
    assert q_block == (1 if not prefill else 32 if group == 3 else 16)
    assert default["cute_mma_dag"] == (
        dag.MMA_DAG_TCGEN05 if prefill else dag.MMA_DAG_WARP
    )
    assert dag.mma_dag_configured_ladder(facts, 0) == (
        [1] if not prefill else [4, 8, 16, 32] if group == 3 else [2, 4, 8, 16]
    )
    if prefill:
        assert _configured_ladder(facts, 0) == ((16, 32) if group == 3 else (8, 16))


def test_head_group_rows_padded_to_a_power_of_two() -> None:
    # A group of three at 16 tokens a tile: 48 rows on a 64-row fragment.
    # Row r reads token r // 3 and head r % 3 of the query and of the
    # output, and the causal mask's query position of row r is r // 3; the
    # rows from 48 on load as zero and are not stored, and the KV head is
    # tile_h.begin // 3.
    bound = _group_bound(3, True)
    with cpu_target():
        source = bound.to_code(
            helion.Config(block_sizes=[16, 4, 4], cute_mma_dag="warp")
        )
    loads = re.findall(
        r"md_zf\w* = cutlass\.Int32\(16\) if (?:(\d+) \+ )?md_pr\d+ < 48 and "
        r"md_iv_\d+ \+ \(?(?:\d+ \+ )?md_pr\d+\)? // 3 < md_scalar_\d+",
        source,
    )
    assert sorted(int(offset or 0) for offset in loads) == [0, 16, 32, 48]
    assert re.search(
        r"cp_async_16_zfill\(md_t0 \+ md_pr\d+ \* 256 \+ md_pz\d+ \* 16, md_base_\d+ "
        r"\+ cutlass\.Int64\(md_iv_\d+ \+ md_pr\d+ // 3\) \* 3072 \+ cutlass\.Int64\("
        r"tile_offset_\d+ \+ md_pr\d+ % 3\) \* 256",
        source,
    )
    stores = re.findall(
        r"if md_L0_rowl(?: \+ (\d+))? < 48 and md_iv_\d+ \+ \(?md_L0_rowl(?: \+ \d+)?"
        r"\)? // 3 < md_scalar_\d+:\n\s+_helion_mma_dag\.stg_b32\(md_base_\d+ \+ "
        r"cutlass\.Int64\(md_iv_\d+ \+ \(?md_L0_rowl(?: \+ \d+)?\)? // 3\) \* 3072 "
        r"\+ cutlass\.Int64\(md_a\d+ \+ \(?md_L0_rowl(?: \+ \d+)?\)? % 3\) \* 256",
        source,
    )
    assert stores
    assert re.search(r"cutlass\.Int32\(\(?md_L1_rowl(?: \+ 8)?\)? // 3\)", source)
    # (The warp mode fills the dead rows' scores ahead of the reductions.)
    assert re.search(
        r"md_v_\d+ = md_v_\d+ if md_L1_rowl < 48 else cutlass\.Float32\(float\('-inf'\)\)",
        source,
    )
    assert re.search(r"cutlass\.Int64\(tile_offset_\d+ // 3\) \* 256", source)
    # A group of four keeps whole 64-row tiles: no row guard of 48.
    assert " < 48 " not in _source(block_sizes=[16, 4, 4], cute_mma_dag="warp")


@pytest.mark.parametrize(("group", "q_block"), [(3, 32), (7, 16)])
def test_head_group_tensor_memory_box(group: int, q_block: int) -> None:
    # On tensor memory the query rows of a group of three at 32 tokens are
    # one box of 96 rows (64 columns, three heads, 32 tokens) in the first
    # rows of a 128-row tile; the barrier expects those rows' bytes.  The
    # rows from 96 on are dead: the epilogue warp holding only such rows
    # skips the epilogue work, the query tile's limit pass and the stored
    # packets keep them out, and the store goes out as one box where its
    # last row, 95, exists.  A group of seven at 16 tokens: 112 rows.
    rows = group * q_block
    bound = _group_bound(group, True)
    with cpu_target():
        source = bound.to_code(
            helion.Config(block_sizes=[q_block, 4, 4], cute_mma_dag="tcgen05")
        )
    assert f"'tma0_dims': [2, 1, 0], 'tma0_box': [64, {group}, {q_block}]" in source
    assert f"'tma3_dims': [2, 1, 0], 'tma3_box': [64, {group}, {q_block}]" in source
    assert f"mbarrier_arrive_expect_tx(md_sfr, {rows * 128 * 2})" in source
    assert (
        f"md_live = cute.arch.make_warp_uniform(cutlass.Int32(1) if md_warp % 4 "
        f"* 32 < {rows} and md_iv_6 + md_warp % 4 * 32 // {group} < md_scalar_1"
    ) in source
    assert f"md_lrow = md_row128 < {rows} and " in source
    assert re.search(
        rf"md_whole = cute\.arch\.make_warp_uniform\(cutlass\.Int32\(1\) if "
        rf"md_iv_\d+ \+ {rows - 1} // {group} < md_scalar_\d+",
        source,
    )
    limit_pass = re.findall(
        rf"if not \(md_prow\w* < {rows} and md_iv_\d+ \+ md_prow\w* // {group} <",
        source,
    )
    stored = re.findall(
        rf"if md_prow\w* < {rows} and md_iv_\d+ \+ md_prow\w* // {group} < "
        rf"md_scalar_\d+:\n\s+md_w",
        source,
    )
    assert len(limit_pass) == 16 and len(stored) == 16
    # The dead rows meet no live row: their scores take no fill.
    assert f"md_row128 < {rows} else" not in source
    # The query tile's limit pass runs only where its last row, 95, does
    # not exist.
    assert re.search(
        rf"if not md_iv_\d+ \+ {rows - 1} // {group} < md_scalar_\d+:\n"
        rf"\s+md_prow = ",
        source,
    )


def test_head_group_tensor_memory_needs_one_box(tmp_path: Path) -> None:
    # A query tile read through a table, a box per token: three rows of a
    # group of three are no whole swizzle period, and a tile of padded rows
    # is one box or none, so the tensor-memory mode is not offered.  With a
    # group of four the facts stand (the config decides on the boxes).
    module = example_variant(
        tmp_path,
        "loop_query_groups",
        (_FULL_BLOCK_N, _FULL_BLOCK_N + _LOOP_QUERY),
        (_FULL_SCORES, _FULL_SCORES.replace("hl.dot(qt, k", "hl.dot(qf, k")),
    )
    for heads, admitted in (((12, 4), False), ((32, 8), True)):
        args = paged_batch(
            [1, 5, 40],
            [40, 37, 200],
            num_heads=heads[0],
            num_kv_heads=heads[1],
            head_dim=128,
        )
        facts = _bind(module, args).config_spec.cute_mma_dag_facts
        assert facts is not None
        assert (facts.tcgen05 is not None) == admitted


# The kernel's parameter and argument of the flattened block table, beside
# which a variant passes a table of its own.
_TABLE_PARAMETER = (
    "    block_tables_flat: torch.Tensor,  # [num_seqs * block_table_stride]\n"
)
_TABLE_ARGUMENT = "        block_table.reshape(-1),\n"


def _keeps_the_ordinary_lowering(bound: BoundKernel[object]) -> None:
    """``bound`` is a binding of a program whose folded tile the owner
    stages at no config: no runtime-owner binding, ``off`` leading, and
    the default in it, rendered."""
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.declined_folded_tiles
    assert not cute_env_state(bound.env).runtime_owner_only
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices[0] == "off"
    default = spec.default_config()
    assert spec.normalized_config(default).config["cute_mma_dag"] == "off"
    with cpu_target():
        bound.to_code(default)


def test_head_group_query_through_an_int64_table(tmp_path: Path) -> None:
    # Rows padded under every config -- a group of three at any bucket, a
    # group of four in a bucket of one token or with a q_block that a lead
    # axis owns as well, which normalization pins to one row -- are staged
    # under a row predicate in the warp mode and as one box in tensor
    # memory.  Neither takes query rows read through a table of int64
    # indices: the owner lowers no config, and the binding keeps ``off`` and
    # the ordinary lowering.
    table = (
        (_TABLE_PARAMETER, _TABLE_PARAMETER + "    token_table: torch.Tensor,\n"),
        (
            _TABLE_ARGUMENT,
            _TABLE_ARGUMENT
            + "        torch.arange(q.size(0) + 64, device=q.device),\n",
        ),
        (
            _FULL_BLOCK_N,
            _FULL_BLOCK_N + _LOOP_QUERY.replace("block_tables_flat", "token_table"),
        ),
        (_FULL_SCORES, _FULL_SCORES.replace("hl.dot(qt, k", "hl.dot(qf, k")),
    )
    module = example_variant(tmp_path, "int64_query_table", *table)
    lead = example_variant(tmp_path, "int64_query_table_lead", *_LEAD_BLOCK, *table)
    for variant, heads, lens in (
        (module, (12, 4), ([1, 5, 40], [40, 37, 200])),
        (module, (16, 4), _DECODE_BATCH),
        (lead, (16, 4), ([1, 5, 40], [40, 37, 200])),
    ):
        args = paged_batch(
            *lens, num_heads=heads[0], num_kv_heads=heads[1], head_dim=128
        )
        _keeps_the_ordinary_lowering(_bind(variant, args))


def test_pass_over_a_head_group_query(tmp_path: Path) -> None:
    # A pointwise pass over the query tile (scaled after its flatten): the
    # passes address an element of their source by two tile dims, and the
    # query of a head group, [q_block, G, head_dim], has three.  At a group
    # of three, as at four, the owner lowers no config, the binding keeps
    # ``off``, and a config that names the warp mode is declined, not
    # rendered.  (Tensor memory also refuses such a pass under the query's
    # row limit, which its box would not apply.)
    module = example_variant(tmp_path, "scaled_query", _SCALED_QUERY)
    args = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=12, num_kv_heads=4, head_dim=128
    )
    bound = _bind(module, args)
    _keeps_the_ordinary_lowering(bound)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is None
    with (
        cpu_target(),
        pytest.raises(helion.exc.BackendUnsupported, match="other than two dims"),
    ):
        bound.to_code(helion.Config(block_sizes=[16, 4, 4], cute_mma_dag="warp"))


_EPILOGUE = "            acc = acc / l_i[:, None]\n"


def test_head_group_scalar_sum_keeps_the_fill(tmp_path: Path) -> None:
    # A row vector summed into a scalar in the epilogue (``l_i.sum(0)``) at
    # a group of three in tensor memory: the rows from 48 of the 64-row
    # tile are dead, holding what no box wrote, and the scalar sum keeps
    # their fill, as the warp mode does.
    module = example_variant(
        tmp_path,
        "scalar_sum",
        (_EPILOGUE, "            acc = acc / l_i[:, None] + l_i.sum(0)\n"),
    )
    args = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=12, num_kv_heads=4, head_dim=128
    )
    bound = _bind(module, args)
    config = helion.Config(block_sizes=[16, 4, 4], cute_mma_dag="tcgen05")
    with cpu_target():
        source = bound.to_code(config)
    assert re.search(
        r"(md_v_\d+) = md_vv\d+ if md_row64 < 48 else cutlass\.Float32\(0\.0\)\n"
        r"\s+md_s_\d+ = _helion_mma_dag\.lane_group_sum\(\1, 16\)",
        source,
    )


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


def test_program_order_source() -> None:
    source = _source(block_sizes=[32, 4, 4], cute_mma_dag_lookahead="off")
    assert "md_pre0" not in source
    full = source.split("for md_i1 in cutlass.range(")[0]
    full = full.split("for md_i in cutlass.range(")[1]
    assert full.count("tcgen05_commit(md_cb") == 2


def test_warp_source() -> None:
    source = _source(block_sizes=[4, 2, 2])
    assert "_helion_mma_dag" in source and "tcgen05" not in source
    # A decode tile's four rows ride a sixteen-row fragment.
    assert _normalized(block_sizes=[1, 4, 4])["cute_mma_dag"] == "warp"


def test_one_stage_ring_unrolls_at_most_twice() -> None:
    # ptxas assembled this one-stage tile at unroll 4 (with two of its L2
    # hint patterns) into a kernel whose boundary-loop copies land on stale
    # addresses (NaN outputs; ``MMA_DAG_ONE_STAGE_MAX_UNROLL``): a pinned
    # config is refused, and the search's repair halves the unroll.
    config = {
        "block_sizes": [1, 2, 1],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 2,
        "cute_mma_dag_stages": 1,
        "cute_mma_dag_unroll": 4,
    }
    with pytest.raises(
        helion.exc.InvalidConfig, match="one-stage ring unrolls at most 2"
    ):
        _normalized(**config)
    bound = _bound()
    repaired = helion.Config(**config)
    with cpu_target(), bound.env:
        bound.config_spec.normalize(repaired, _fix_invalid=True)
    assert {key: repaired[key] for key in config} == {
        **config,
        "cute_mma_dag_unroll": 2,
    }
    # A winner that an autotune cache holds from before the cap is one the
    # backend refuses: a cache miss, which is tuned again, rather than a
    # config refused on every call.
    spec = bound.config_spec
    with cpu_target(), bound.env:
        assert spec.backend.refuses_cached_config(spec, helion.Config(**config))
        assert not spec.backend.refuses_cached_config(
            spec, helion.Config(**{**config, "cute_mma_dag_unroll": 2})
        )
    # A deeper ring and an unroll of two are kept.
    assert (
        _normalized(**{**config, "cute_mma_dag_stages": 2})["cute_mma_dag_unroll"] == 4
    )
    assert (
        _normalized(**{**config, "cute_mma_dag_unroll": 2})["cute_mma_dag_unroll"] == 2
    )


def test_one_stage_unroll_cap_names_its_assembler(tmp_path: Path) -> None:
    # The cap was measured against one assembler: the tile above, compiled
    # offline at its repaired unroll, names the CuTe DSL's embedded ptxas.
    # Another assembler may assemble unroll 4 correctly, or other tiles
    # wrongly: measure the one-stage configs again and update the pin.
    bound = _bound()
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    args = kernel_arguments(module, paged_batch([1, 5, 40], [40, 37, 200], **_HEADS))
    config = helion.Config(
        block_sizes=[1, 2, 1],
        cute_mma_dag="warp",
        cute_mma_dag_warps=2,
        cute_mma_dag_stages=1,
        cute_mma_dag_unroll=2,
    )
    with cpu_target():
        source = bound.to_code(config)
    # Both KV loops (the boundary and the full pages) walk the ring.
    assert source.count("unroll=2") == 2
    kernel = compile_offline(bound, args, source, tmp_path)
    assert kernel.assembler == dag.MMA_DAG_ONE_STAGE_ASSEMBLER, (
        f"The CuTe DSL's assembler ({kernel.assembler!r}; None: the cubin names "
        f"none) is not {dag.MMA_DAG_ONE_STAGE_ASSEMBLER!r}, the one "
        "MMA_DAG_ONE_STAGE_MAX_UNROLL was measured against.  Re-measure the "
        "one-stage unroll-4 tiles of examples/paged_attention.py's warp mode "
        "on a GPU (outputs against paged_attention_reference, compute-sanitizer "
        "racecheck), then set MMA_DAG_ONE_STAGE_ASSEMBLER to this assembler "
        "and keep or update the cap, or lift the cap if none of them goes wrong."
    )


def test_tensor_memory_tiles() -> None:
    # 64 or 128 fragment rows; 128 keys a tile would hold two 128-column
    # rows (the scores and the weights) in a thread's registers.
    with pytest.raises(helion.exc.InvalidConfig, match="64, 128"):
        _normalized(
            block_sizes=[8, 4, 4], cute_mma_dag="tcgen05", cute_mma_dag_stages=2
        )
    with pytest.raises(helion.exc.InvalidConfig, match="256 fp32 columns"):
        _normalized(
            block_sizes=[32, 4, 8], cute_mma_dag="tcgen05", cute_mma_dag_stages=2
        )


def _repaired(**config: object) -> dict[str, object]:
    """``config`` as the search normalizes it (``fix_invalid``)."""
    bound = _bound()
    normalized = dict(helion.Config(**config).config)
    with cpu_target(), bound.env:
        bound.config_spec.normalize(normalized, _fix_invalid=True)
    return normalized


# Eight warps over 32 tokens (128 rows) at two pages a tile, six ring slots:
# the warp mode's operand tiles fit in shared memory under the layout
# solver's routes, and exchanging the two P @ V fragments through shared
# memory as well (``cute_mma_dag_exchange='smem'``) adds 16 KiB.
_SMEM_EXCHANGE = {
    "block_sizes": [32, 4, 2],
    "cute_mma_dag": "warp",
    "cute_mma_dag_warps": 8,
    "cute_mma_dag_stages": 6,
    "cute_mma_dag_exchange": "smem",
}


def test_shared_memory_exchange_counts_in_the_warp_mode() -> None:
    # The planner would refuse the config ("246272 B of shared memory exceed
    # the capacity"): normalization refuses it, or, as the search does,
    # exchanges through registers where they serve and keeps the tile.
    with pytest.raises(
        helion.exc.InvalidConfig,
        match=r"cute_mma_dag_exchange='smem': 6 stages of operand tiles need "
        r"246272 B of shared memory \(capacity 232448\)",
    ):
        _normalized(**_SMEM_EXCHANGE)
    repaired = _repaired(**_SMEM_EXCHANGE)
    assert repaired["cute_mma_dag_exchange"] == "auto"
    assert repaired["block_sizes"] == [32, 4, 2]
    assert (repaired["cute_mma_dag_warps"], repaired["cute_mma_dag_stages"]) == (8, 6)
    assert "_helion_mma_dag" in _source(**repaired)
    # At four slots the exchange tiles fit: the config is left as it is.
    fits = {**_SMEM_EXCHANGE, "cute_mma_dag_stages": 4}
    assert _normalized(**fits)["cute_mma_dag_exchange"] == "smem"
    assert _repaired(**fits)["cute_mma_dag_exchange"] == "smem"


def test_repaired_tile_keeps_a_shared_memory_exchange_that_fits() -> None:
    # One warp cannot run 64 tokens (256 rows): the config is refused, and
    # the repair, which searches under the solver's routes, halves q_block
    # to 32 tokens at eight warps and keeps the stage depth.  The exchange
    # is judged at the repaired tile: it stays ``smem`` where its tiles fit
    # beside the tile's (four slots) and takes the solver's routes where
    # they do not (six).
    config = {**_SMEM_EXCHANGE, "block_sizes": [64, 4, 4], "cute_mma_dag_warps": 1}
    for stages, exchange in ((6, "auto"), (4, "smem")):
        repaired = _repaired(**{**config, "cute_mma_dag_stages": stages})
        assert repaired["block_sizes"] == [32, 4, 4]
        assert (repaired["cute_mma_dag_warps"], repaired["cute_mma_dag_stages"]) == (
            8,
            stages,
        )
        assert repaired["cute_mma_dag_exchange"] == exchange


def test_unnamed_stages_are_chosen_under_the_shared_memory_exchange() -> None:
    # A config that names the exchange but not the stages takes the deepest
    # ring that runs its tile under that exchange: four slots, where the
    # solver's routes would take six.  Where none runs it with the exchange
    # tiles (six stages named, the warps left out), the warps are chosen
    # under the solver's routes, and the exchange is judged at them:
    # refused, or as the search normalizes it, the solver's routes.
    exchange = {
        key: value
        for key, value in _SMEM_EXCHANGE.items()
        if key != "cute_mma_dag_stages"
    }
    for normalized in (_normalized(**exchange), _repaired(**exchange)):
        assert normalized["cute_mma_dag_stages"] == 4
        assert normalized["cute_mma_dag_exchange"] == "smem"
    exchange.pop("cute_mma_dag_warps")
    assert _normalized(**exchange)["cute_mma_dag_stages"] == 4
    six = {**exchange, "cute_mma_dag_stages": 6}
    with pytest.raises(
        helion.exc.InvalidConfig,
        match=r"cute_mma_dag_exchange='smem': 6 stages of operand tiles need "
        r"246272 B of shared memory \(capacity 232448\)",
    ):
        _normalized(**six)
    repaired = _repaired(**six)
    assert (repaired["cute_mma_dag_warps"], repaired["cute_mma_dag_stages"]) == (8, 6)
    assert repaired["cute_mma_dag_exchange"] == "auto"


def test_repair_resizes_the_configured_blocks() -> None:
    # The example's tiles are its configured blocks: q_block sizes the rows
    # (4 * q_block) and the query rows' vector (q_block), each loop's pages
    # its keys (16 * pages).  A refused tile is repaired through them, and
    # the config's block sizes carry the repaired tile.
    facts = _bound().config_spec.cute_mma_dag_facts
    assert facts is not None
    sizes, warps, stages = dag.mma_dag_repair(facts, {0: 64, 1: 32, 2: 32}, 4, 2)
    assert ({block: sizes[block] for block in (0, 1, 2)}, warps, stages) == (
        {0: 16, 1: 8, 2: 8},
        8,
        2,
    )
    assert dag.mma_dag_config_reason(facts, sizes, warps, stages) is None
    # A halving of q_block halves both of its rdims, down to the padded
    # row: two tokens are eight rows of a sixteen-row fragment, as one is.
    assert dag.mma_dag_configured_halving(facts, {**sizes, 0: 8}, 0) == 32
    assert dag.mma_dag_configured_halving(facts, {**sizes, 0: 2}, 0) is None
    # The tensor-memory repair walks q_block onto its 64- and 128-row tiles
    # rather than leaving the mode.  Each block tries its requested size
    # first, then its ladder: the 64-key tile of four pages before 128, 32
    # and 16 keys.
    assert _configured_ladder(facts, 0) == (16, 32)
    assert _configured_ladder(facts, 1) == (4, 8, 2, 1)
    tensor = tcgen05_repair(facts, {0: 8, 1: 4, 2: 4}, 4, 2)
    assert tensor is not None
    assert {block: tensor[0][block] for block in (0, 1, 2)} == {0: 16, 1: 4, 2: 4}
    # Two pages a loop run at 64 rows: only q_block moves.
    tensor = tcgen05_repair(facts, {0: 8, 1: 2, 2: 2}, 4, 2)
    assert tensor is not None
    assert {block: tensor[0][block] for block in (0, 1, 2)} == {0: 16, 1: 2, 2: 2}
    # 16 pages (256 keys) and 8 (128 keys) hold too many fp32 columns a
    # thread at 64 rows: both loops take four pages, not one.
    tensor = tcgen05_repair(facts, {0: 16, 1: 16, 2: 16}, 4, 2)
    assert tensor is not None
    assert {block: tensor[0][block] for block in (0, 1, 2)} == {0: 16, 1: 4, 2: 4}
    repaired = _repaired(
        block_sizes=[64, 32, 32],
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=2,
    )
    assert repaired["block_sizes"] == [16, 8, 8]
    assert (repaired["cute_mma_dag_warps"], repaired["cute_mma_dag_stages"]) == (8, 2)
    assert "_helion_mma_dag" in _source(**repaired)


# The example's ``main`` batches: decodes, prefills and a 2048-token prompt
# (q_block up to 2048), and 32 decodes (a q_block of one).
_MAIN_BATCHES = {
    "mixed": (
        [1, 1, 1, 128, 512, 2048, 333, 1],
        [4096, 1023, 77, 512, 1024, 2048, 1000, 3],
    ),
    "decode": ([1] * 32, [1024 + 7 * i for i in range(32)]),
}


@functools.cache
def _main_bound(batch: str) -> BoundKernel[object]:
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    return _bind(module, paged_batch(*_MAIN_BATCHES[batch], **_HEADS))


def test_repair_keeps_a_configured_block_in_its_range() -> None:
    # The decode batch's bucket registers q_block over (1, 1): a refused
    # request of 32 tokens (an example config written for prefills) is
    # repaired from one token, which runs at the requested warps and stages,
    # rather than keeping 128 rows for the bucket's four at eight warps.
    facts = _main_bound("decode").config_spec.cute_mma_dag_facts
    assert facts is not None
    assert facts.configured_ranges[0] == (0, 1, 1)
    sizes, warps, stages = dag.mma_dag_repair(facts, {0: 32, 1: 4, 2: 4}, 2, 4)
    assert ({block: sizes[block] for block in (0, 1, 2)}, warps, stages) == (
        {0: 1, 1: 4, 2: 4},
        2,
        4,
    )


# The example with its query blocks counted by a root tile of q_block
# tokens, which tiles no dot: q_block's block is a lead's as well as the
# block of the configured rows.
_LEAD_BLOCK = (
    (_LEAD, "    num_q_blocks = q.size(0) + num_seqs * q_block_size\n"),
    (
        "[num_q_blocks, num_heads], block_size=[1, num_queries_per_kv]",
        "[num_q_blocks, num_heads], block_size=[q_block_size, num_queries_per_kv]",
    ),
    ("        gid = q_blk_tile.begin\n", "        gid = q_blk_tile.id\n"),
)


def test_repair_leaves_a_lead_block_at_one_row(tmp_path: Path) -> None:
    # Normalization pins a lead to one row: four rows of a padded 16-row
    # fragment, which no tensor-memory tile takes.  The repair keeps the
    # block there, so a tensor-memory request takes the warp mode rather
    # than a 64-row tile that the next normalization undoes.
    bound = _bind(example_variant(tmp_path, "lead_block", *_LEAD_BLOCK))
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    leads = [axis.block_id for axis in facts.axes if axis.kind == dag.AXIS_LEAD]
    assert 0 in leads and any(axis.configured == (0, 4) for axis in facts.axes)
    assert dag.mma_dag_configured_repair_sizes(facts, {0: 1, 1: 4, 2: 4}) == {
        1: 4,
        2: 4,
    }
    config = dict(helion.Config(block_sizes=[1, 4, 4], cute_mma_dag="tcgen05"))
    with cpu_target(), bound.env:
        spec.normalize(config, _fix_invalid=True)
        assert (config["block_sizes"], config["cute_mma_dag"]) == ([1, 4, 4], "warp")
        assert dict(spec.normalized_config(config)) == config


@pytest.mark.parametrize("batch", sorted(_MAIN_BATCHES))
def test_random_draws_repair_to_configs_that_run(batch: str) -> None:
    # A search decodes its random draws with the repair (``fix_invalid``)
    # and admits a config only where strict normalization keeps it, as
    # ``to_code`` does first: every repaired draw must pass, and one renders
    # (the first tensor-memory draw where the mode has tiles, as the mixed
    # batch's 64- and 128-row ones).
    bound = _main_bound(batch)
    spec = bound.config_spec
    state = random.getstate()
    random.seed(5284)
    try:
        with cpu_target(), bound.env:
            generation = spec.create_config_generation()
            configs = [
                generation.unflatten(generation.random_flat()) for _ in range(64)
            ]
            for config in configs:
                spec.normalize(copy.deepcopy(config.config))
    finally:
        random.setstate(state)
    modes = {config["cute_mma_dag"] for config in configs}
    assert modes == ({"tcgen05", "warp"} if batch == "mixed" else {"warp"})
    shown = next(
        config
        for config in configs
        if config["cute_mma_dag"] == ("tcgen05" if batch == "mixed" else "warp")
    )
    with cpu_target():
        assert "_helion_mma_dag" in bound.to_code(shown)
