"""Generic configs retain their existing kernels under the epilogue planner.
The thread-local epilogue planner admitted its ordinary source forms (a row
mask, ``hl.arange`` columns, scalar operands and side-load indices, a carrier
of the accumulator) after kernels in those forms existed.  Some of them
compiled through the generic CuTe lowering, with configs written and saved
for it. The planner restricts these forms to a program that splits a view
of a factored accumulator axis, such as the gate of interleaved panels.
The generic emitter can also run a checked exchange for a static compressed
output where the configuration satisfies its layout and memory requirements.
Every other kernel is what it was: no tcgen05 candidate, with the default
config, the seeds and the code it had.  A kernel with such a split is not
planned either beside a second contraction, or with a statement of its own
beside the contraction.  Kernels in the index idiom, whose configs were
tcgen05 configs all along, keep that.  Every test binds on CPU for a GB300
and compares generated source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast
from unittest import mock

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import cute_mma
from helion._compiler.cute import cute_reshape
from helion._compiler.cute import fragment_epilogue
from helion._compiler.cute.autotune.config_keys import CUTE_CONFIG_KEYS
from helion._compiler.cute.autotune.config_keys import CUTE_DEBUG_KEYS
from helion._compiler.cute.tcgen05_config import names_tcgen05_option
from helion._compiler.device_ir import GraphInfo
from helion._compiler.device_ir import HelperFunctionGraphInfo
from helion._compiler.device_ir import RootGraphInfo
from helion._testing import cute_epilogue
import helion.language as hl
from helion.language import memory_ops
from helion.language import random_ops
from helion.language import reduce_ops
from helion.language import scan_ops
from helion.language import view_ops
from helion.language.atomic_ops import ATOMIC_OPS

if TYPE_CHECKING:
    from collections.abc import Generator

    from torch.fx.node import Node

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

OPS = cute_epilogue.operands()
# ``dist_value``: the batched product scaled by ``row_scale[e, m]`` and
# ``post[e]`` at full width.
SCALED = (OPS.a, OPS.w, OPS.row_scale, OPS.post)
REFERENCE = (*SCALED, "swiglu")
NATIVE = cute_epilogue.dense_config()
# The refusal of the generic lowering for a split of interleaved panels.
MOVES = (
    "consumed by split: merging or splitting tile dimensions moves elements "
    "between threads"
)
# Kernels in the later forms whose program has the split: the planner's.
PLANNED = {
    "dist_fresh": (
        cute_epilogue.dist_fresh,
        (*SCALED, OPS.edges, "raw", "swiglu", "arange", "none", 8),
    ),
    "dist_caller": (
        cute_epilogue.dist_caller,
        (*SCALED, OPS.edges, OPS.out, "scaled", "swiglu", "live"),
    ),
}
# Kernels in the later forms without it.  ``dist_value`` keeps the tile's
# shape: the generic lowering compiles it, and by default the planner of
# tensor-core programs (``cute_mma_dag``).  Pairs of one element
# turn a dimension into three of which one is static and larger than one;
# where the columns are two, the generic lowering can own such a pair
# dimension by its size, so the planner leaves the form alone.
KEPT = {
    "dist_value": (cute_epilogue.dist_value, SCALED),
    "pairs_of_one": (
        cute_epilogue.dist_fresh,
        (*SCALED, OPS.edges, "scaled", "swiglu", "arange", "none", 1),
    ),
}
# Configs of the generic lowering: the default ``dist_value`` printed and
# saved before the later forms (every key of the generic search surface),
# one that names its tiles alone, and the tile a thread-local plan runs.
OLD_CONFIGS = {
    "saved": {
        "block_sizes": [16, 16, 16],
        "loop_orders": [[0, 1, 2]],
        "load_eviction_policies": ["", "", "", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "default",
        "cute_proven_bounds": False,
        "cute_pdl": False,
        "cute_vector_widths": [1, 1, 1, 1],
        "cute_lane_layouts": ["blocked", "blocked", "blocked", "blocked"],
        "cute_collective_mma": False,
        "cute_collective_compute": "warp",
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_seed": False,
        "cute_collective_tmem_a": False,
        "cute_collective_stages": 1,
        "cute_collective_copy": "scalar",
        "cute_collective_recipe": "scalar",
        "cute_collective_operand_packets": False,
        "cute_collective_epilogue": "scalar",
        "cute_gathered_mma_n": 256,
        "cute_gathered_mma_stages": 3,
        "cute_register_chain": False,
    },
    "block_sizes_only": {"block_sizes": [16, 16, 16]},
    "thread_local_tile": {"block_sizes": [128, 128, 64]},
}
# Tiles of the generic lowering: small, uneven, and the thread-local plan's.
GENERIC_TILES = ([16, 16, 16], [128, 128, 64], [1, 16, 16], [8, 32, 64], [64, 2, 256])


@pytest.fixture(autouse=True)
def _gb300() -> Generator[None, None, None]:
    with cute_epilogue.gb300_render_target():
        yield


def _before_the_forms(
    kernel: Kernel[torch.Tensor], args: tuple[object, ...]
) -> BoundKernel:
    """What the kernel was before the planner took the later forms: bound by
    a planner that owns no epilogue."""
    declined = fragment_epilogue.Tcgen05FragmentEpilogueCandidate(
        fragment_epilogue.Tcgen05EpilogueDecline("E-NODE", "not an epilogue operator")
    )
    with mock.patch.object(
        cute_mma, "analyze_tcgen05_fragment_epilogue_candidate", return_value=declined
    ):
        bound = kernel._bind_isolated(args)
    assert not bound.config_spec.tcgen05.search_enabled
    return bound


def _same_search_start(bound: BoundKernel, before: BoundKernel) -> helion.Config:
    """The default config of ``bound``, which like its seeds is the one of
    ``before``: a config of the generic lowering."""
    default = bound.config_spec.default_config()
    assert default == before.config_spec.default_config()
    assert list(bound.config_spec.compiler_seed_configs) == list(
        before.config_spec.compiler_seed_configs
    )
    assert not names_tcgen05_option(default.config)
    return default


def _thread_moving_splits(bound: BoundKernel) -> set[Node]:
    """The thread-moving splits considered by the fragment epilogue planner."""
    with bound.env, bound.host_function:
        found = {
            cute_reshape.thread_moving_split(node)
            for graph_info in bound.host_function.device_ir.graphs
            for node in graph_info.graph.nodes
        }
    return cast("set[Node]", found - {None})


@pytest.mark.parametrize("name", KEPT)
def test_kernel_without_the_split_keeps_its_lowering(name: str) -> None:
    kernel, args = KEPT[name]
    bound = kernel._bind_isolated(args)
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    assert not _thread_moving_splits(bound)
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    assert "this kernel keeps its lowering" in decline.message
    before = _before_the_forms(kernel, args)
    default = _same_search_start(bound, before)
    if name == "pairs_of_one":
        # The generic lowering refused this kernel, and still does.
        with pytest.raises(exc.BackendUnsupported, match=MOVES):
            bound.to_code(default)
        return
    code = bound.to_code(default)
    assert cute_epilogue.FRAGMENT_LOOP not in code
    assert code == before.to_code(default)
    for old in OLD_CONFIGS.values():
        config = helion.Config(**old)
        assert bound.to_code(config) == before.to_code(config)
    # A tcgen05 config is told why the kernel has none.
    with pytest.raises(
        exc.InvalidConfig, match="E-LIMIT: a program in these source forms"
    ):
        bound.to_code(NATIVE)


@pytest.mark.parametrize("name", PLANNED)
def test_kernel_with_the_split_is_planned(name: str) -> None:
    kernel, args = PLANNED[name]
    bound = kernel._bind_isolated(args)
    state = bound.config_spec.tcgen05
    assert state.search_enabled
    assert state.epilogue_decline is None
    assert cute_epilogue.FRAGMENT_LOOP in bound.to_code(
        bound.config_spec.default_config()
    )
    (split,) = _thread_moving_splits(bound)
    assert split.target is view_ops.split
    before = _before_the_forms(kernel, args)
    spec = before.config_spec
    ordinary = before.to_code(spec.default_config(), output_origin_lines=False)
    assert "compressed tile split" in ordinary and "split_smem" in ordinary
    # The old generic configurations remain tested: a collective seed cannot
    # own this epilogue and a tile narrower than the panel cannot split it.
    for config in spec.compiler_seed_configs[:8]:
        with pytest.raises(exc.BackendUnsupported, match="unclassified effects"):
            before.to_code(config)
    for sizes in GENERIC_TILES:
        config = helion.Config(block_sizes=list(sizes))
        if sizes[1] < 16:
            with pytest.raises(exc.BackendUnsupported, match=MOVES):
                before.to_code(config)
        elif sizes[:2] == [128, 128]:
            reason = (
                "bytes of shared memory"
                if name == "dist_fresh"
                else "different iteration"
            )
            with pytest.raises(exc.BackendUnsupported, match=reason):
                before.to_code(config)
        else:
            assert "split_smem" in before.to_code(config)


def _later_forms(kernel: Kernel[torch.Tensor], args: tuple[object, ...]) -> object:
    """The later forms the planner names for the kernel's program."""
    analyze = cute_mma.analyze_tcgen05_fragment_epilogue_candidate
    candidates = []

    def spy(*positional: object, **keywords: object) -> object:
        candidates.append(analyze(*positional, **keywords))  # type: ignore[arg-type]
        return candidates[-1]

    with mock.patch.object(
        cute_mma, "analyze_tcgen05_fragment_epilogue_candidate", side_effect=spy
    ):
        kernel._bind_isolated(args)
    (forms,) = {candidate.ordinary_forms for candidate in candidates}
    return forms


def test_later_forms_are_named() -> None:
    # A store by the tiles themselves; only the side loads are scalar.
    assert _later_forms(*KEPT["dist_value"]) == ("scalar side-load index",)
    # The Dist-MoE W13 epilogue with a row mask, into the caller's tensor.
    assert _later_forms(*PLANNED["dist_caller"]) == (
        "store mask",
        "hl.arange",
        "scalar operand",
        "scalar side-load index",
    )
    # The accumulator consumed by a view without a cast first.
    assert "accumulator carrier" in _later_forms(*PLANNED["dist_fresh"])


def test_row_masked_chain_keeps_the_generic_lowering() -> None:
    # A whitelisted chain whose store carries a row mask is the planner's to
    # judge, and it builds no row-masked store of the tile's shape: the kernel
    # keeps the generic lowering, and a tcgen05 config is told why.
    bound = masked_product._bind_isolated((OPS.a, OPS.w, OPS.edges))
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    assert state.epilogue_decline is not None
    assert state.epilogue_decline.code == "E-LIMIT"
    assert "tcgen05" not in bound.to_code(bound.config_spec.default_config())
    with pytest.raises(exc.InvalidConfig, match="E-LIMIT: a row mask on a store"):
        bound.to_code(cute_epilogue.dense_config())


def test_index_idiom_configs_are_tcgen05_configs() -> None:
    tile = helion.Config(block_sizes=[128, 128, 64])
    bound = cute_epilogue.reference._bind_isolated(REFERENCE)
    assert bound.config_spec.tcgen05.search_enabled
    assert _later_forms(cute_epilogue.reference, REFERENCE) == ()
    code = bound.to_code(tile)
    assert cute_epilogue.FRAGMENT_LOOP in code
    declared = helion.kernel(
        cute_epilogue.reference.fn,
        backend="cute",
        static_shapes=True,
        fast_math=False,
        config=tile,
    )._bind_isolated(REFERENCE)
    assert declared.config_spec.tcgen05.search_enabled
    assert declared.to_code() == code
    with pytest.raises(exc.BackendUnsupported, match="C-RESIDENCY"):
        bound.to_code(helion.Config(block_sizes=[16, 16, 16]))


@pytest.mark.parametrize("group", [8, 1])
def test_store_at_a_tile_begin_beside_index_tensors_was_a_candidate(group: int) -> None:
    # ``out[tile.begin, rows, columns]`` with index tensors is no later form:
    # such a kernel was a tcgen05 candidate before, whatever its pairs, and
    # stays one.
    args = (*SCALED, OPS.edges, "rounded", "swiglu", "index", "none", group)
    assert _later_forms(cute_epilogue.dist_fresh, args) == ()
    bound = cute_epilogue.dist_fresh._bind_isolated(args)
    assert bound.config_spec.tcgen05.search_enabled
    assert names_tcgen05_option(bound.config_spec.default_config().config)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def mirrored_batch(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A program of the tile's shape stored at the mirrored batch: a scalar
    store subscript that is an expression of the tile's begin."""
    batches = a.shape[0]
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.float64)
        out[batches - 1 - e, m, n] = (torch.sin(v) + torch.cos(v)).to(torch.bfloat16)
    return out


def test_store_at_an_expression_of_a_tile_begin_keeps_its_lowering() -> None:
    # ``out[batches - 1 - tile.begin, rows, columns]`` names no block of the
    # contraction: the kernel was no tcgen05 candidate and compiled through
    # the generic lowering, and it still does, under the configs it had.
    args = (OPS.a, OPS.w, torch.empty([4, 128, 512], dtype=torch.bfloat16))
    bound = mirrored_batch._bind_isolated(args)
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    assert state.epilogue_decline is not None
    assert state.epilogue_decline.code == "E-STORE"
    before = _before_the_forms(mirrored_batch, args)
    default = _same_search_start(bound, before)
    tiles = [
        helion.Config(block_sizes=[16, 16, 16]),
        helion.Config(**OLD_CONFIGS["thread_local_tile"]),
    ]
    for config in (default, *tiles):
        code = bound.to_code(config)
        assert "tcgen05" not in code
        assert code == before.to_code(config)
    with pytest.raises(exc.InvalidConfig, match="E-STORE: the store subscripts"):
        bound.to_code(NATIVE)


@helion.kernel(backend="cute", static_shapes=True)
def broadcast_parts(
    scale: torch.Tensor, x: torch.Tensor, out: torch.Tensor, parts: torch.Tensor
) -> torch.Tensor:
    """A scalar expanded over a tile, viewed as groups of eight pairs and
    split: every thread holds the one element, whatever the view."""
    for t0, t1, t2 in hl.tile([x.shape[0], x.shape[1], x.shape[2]]):
        wide = scale[t0.begin].expand(t0.block_size)
        lo, hi = hl.split(wide.reshape(t0.block_size // 16, 8, 2))
        rows = t0.begin // 16 + hl.arange(t0.block_size // 16)
        parts[rows[:, None], hl.arange(8)[None, :]] = lo + hi
        out[t0, t1, t2] = x[t0, t1, t2]
    return out


def test_split_of_a_broadcast_value_keeps_its_lowering() -> None:
    # The view has the shape of the planner's gate (one dimension of a block
    # into three, two of them static), but its input is a shape chain that
    # ends in one element: the generic lowering proves that every thread
    # reads its own, where the static dimensions find blocks of their sizes
    # (tiles of 8 and 2 here).  It is no thread-moving split, and compiles.
    x = torch.empty([64, 8, 2], dtype=torch.float32)
    args = (torch.empty([64]), x, torch.empty_like(x), torch.empty([4, 8]))
    bound = broadcast_parts._bind_isolated(args)
    assert not _thread_moving_splits(bound)
    for sizes in ([16, 8, 2], [32, 8, 2]):
        code = bound.to_code(helion.Config(block_sizes=sizes))
        assert "tcgen05" not in code


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def masked_product(
    a: torch.Tensor, w: torch.Tensor, edges: torch.Tensor
) -> torch.Tensor:
    """A batched product whose store is masked by rows: a whitelisted chain
    whose store the chain path does not emit."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2]], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        live = edges[e + 1] - edges[e]
        hl.store(
            out, [e, m, n], acc.to(out.dtype), extra_mask=(m.index < live)[:, None]
        )
    return out


def _gated(acc: torch.Tensor, m: hl.Tile, n: hl.Tile) -> torch.Tensor:
    """The gate of interleaved panels of eight columns, as ``dist_fresh``
    writes it: ``[m, n]`` into ``[m, n // 2]``."""
    panels = (
        acc.to(torch.bfloat16)
        .reshape(m.block_size, n.block_size // 16, 2, 8)
        .permute(0, 1, 3, 2)
    )
    x, y = hl.split(panels)
    x = x.reshape(m.block_size, n.block_size // 2).float()
    y = y.reshape(m.block_size, n.block_size // 2).float()
    return cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def two_contractions(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    out: torch.Tensor,
    scaled: torch.Tensor,
    gated: torch.Tensor,
    second: hl.constexpr,
) -> torch.Tensor:
    """A plain batched product, then the same product again: scaled by rows
    at full width, or gated."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        out[e, m, n] = acc.to(out.dtype)
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        if second == "scaled":
            hl.store(
                scaled,
                [e, m, n],
                (acc * row_scale[e, m].unsqueeze(1)).to(scaled.dtype),
            )
        else:
            cols = n.begin // 2 + hl.arange(n.block_size // 2)
            hl.store(gated, [e, m, cols], _gated(acc, m, n))
    return out


@pytest.mark.parametrize("second", ["scaled", "gated"])
def test_second_contraction_keeps_the_lowering_of_the_first(second: str) -> None:
    out = torch.empty([4, 128, 512], dtype=torch.bfloat16)
    gated = torch.empty([4, 128, 256], dtype=torch.bfloat16)
    args = (OPS.a, OPS.w, OPS.row_scale, out, torch.empty_like(out), gated, second)
    bound = two_contractions._bind_isolated(args)
    state = bound.config_spec.tcgen05
    # The launch that the products share has no warp for each role of a
    # tcgen05 pipeline, so both take the generic lowering.  With a split,
    # where the plan could not own the region beside the first product, that
    # lowering refuses the second one.
    assert not state.search_enabled
    assert state.epilogue_decline is not None
    default = bound.config_spec.default_config()
    assert not names_tcgen05_option(default.config)
    if second == "scaled":
        assert state.epilogue_decline.code == "E-LIMIT"
        code = bound.to_code(default)
        assert "nvgpu.tcgen05" not in code
        assert cute_epilogue.FRAGMENT_LOOP not in code
    else:
        assert state.epilogue_decline.code == "E-REGION"
        assert "2 contractions" in state.epilogue_decline.message
        with pytest.raises(exc.BackendUnsupported, match=MOVES):
            bound.to_code(default)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def write_beside(
    a: torch.Tensor,
    w: torch.Tensor,
    kept: torch.Tensor,
    other: torch.Tensor,
    statement: hl.constexpr,
) -> torch.Tensor:
    """The gated product with a statement of its own that reads nothing of
    the contraction, at the end of the grid loop: a per-element store,
    atomic, print, prefetch or impure instruction."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], _gated(acc, m, n))
        if statement == "copy":
            kept[n] = other[n]
        elif statement == "index":
            kept[n] = (n.index // 16).to(kept.dtype)
        elif statement == "atomic":
            hl.atomic_add(kept, [n], other[n])
        elif statement == "print":
            hl.device_print("column ", kept[n])
        elif statement == "print under an if":
            if other[n.begin] > 0:
                hl.device_print("column ", kept[n])
        elif statement == "prefetch":
            hl.prefetch(kept, [n])
        elif statement == "instruction":
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [kept[n]],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def write_in_another_root(
    a: torch.Tensor, w: torch.Tensor, kept: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """The gated product behind a root loop of its own, which copies
    ``other`` into ``kept``."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for t in hl.tile(kept.shape[0]):
        kept[t] = other[t]
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], _gated(acc, m, n))
    return out


def _writes(bound: BoundKernel) -> tuple[Node, list[Node]]:
    """The program's store of a gated product and the kernel's other
    writes."""
    writes = [
        node
        for graph_info in bound.host_function.device_ir.graphs
        for node in graph_info.graph.nodes
        if node.target is memory_ops.store or node.target in ATOMIC_OPS
    ]
    (program_store,) = (
        node for node in writes if cast("Node", node.args[0]).name != "kept"
    )
    return program_store, [node for node in writes if node is not program_store]


# The statement, the target of the node the predicate names for it and the
# start of its source line, which the decline quotes.
BESIDE = {
    "copy": (memory_ops.store, "kept[n] = other[n]"),
    "index": (memory_ops.store, "kept[n] = (n.index // 16)"),
    "atomic": (hl.atomic_add, "hl.atomic_add(kept, "),
    "print": (hl.device_print, "hl.device_print("),
    # The print is in the graph of the ``if``, nested under the root loop's.
    "print under an if": (hl.device_print, "hl.device_print("),
    "prefetch": (hl.prefetch, "hl.prefetch(kept, "),
    "instruction": (hl.inline_asm_elementwise, "hl.inline_asm_elementwise("),
}


@pytest.mark.parametrize("statement", BESIDE)
def test_effect_beside_the_contraction_is_not_planned(statement: str) -> None:
    # A statement of the kernel's own beside the contraction is no part of the
    # epilogue's program, and the collective path runs the rest of the tile
    # body once a thread: it refuses a per-element store or atomic when it
    # generates the code, and refuses a print or an instruction fed by a
    # per-element load.  The kernel stays what it was: no candidate, with the default
    # config and the seeds of the generic lowering, which refuses its split.
    kept = torch.empty([512], dtype=torch.int32)
    args = (OPS.a, OPS.w, kept, torch.empty_like(kept), statement)
    bound = write_beside._bind_isolated(args)
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-REGION"
    assert "an effect of its own beside the contraction's store" in decline.message
    target, line = BESIDE[statement]
    assert decline.location is not None and line in decline.location
    default = _same_search_start(bound, _before_the_forms(write_beside, args))
    with pytest.raises(exc.BackendUnsupported, match=MOVES):
        bound.to_code(default)
    with pytest.raises(exc.InvalidConfig, match="E-REGION: the kernel has an effect"):
        bound.to_code(NATIVE)
    # The node the predicate names is the statement's.
    program_store, _ = _writes(bound)
    graphs = bound.host_function.device_ir.graphs
    beside = cute_mma.write_beside_collective_matmul(graphs, {program_store})
    assert beside is not None
    assert beside.target is target


@pytest.mark.parametrize("where", ["nowhere", "another root loop"])
def test_write_in_another_root_loop_is_not_beside_the_contraction(where: str) -> None:
    # Another root loop is a grid of its own, emitted whatever the matmul's
    # loop becomes: its store is no statement beside the contraction, and
    # nothing declines the thread-local epilogue for it.
    kept = torch.empty([512], dtype=torch.int32)
    args = (OPS.a, OPS.w, kept, torch.empty_like(kept))
    if where == "nowhere":
        bound = write_beside._bind_isolated((*args, ""))
        code = bound.to_code(bound.config_spec.default_config())
        assert cute_epilogue.FRAGMENT_LOOP in code
    else:
        bound = write_in_another_root._bind_isolated(args)
        # The copy's tile, then the product's. The loops share a launch, which
        # has no warp for each role of the epilogue's pipeline.
        config = cute_epilogue.dense_config(block_sizes=[64, 128, 128, 64])
        with pytest.raises(exc.InvalidConfig, match="tcgen05-enabled"):
            bound.to_code(config)
    assert bound.config_spec.tcgen05.epilogue_decline is None
    program_store, others = _writes(bound)
    assert len(others) == (where == "another root loop")
    graphs = bound.host_function.device_ir.graphs
    assert cute_mma.write_beside_collective_matmul(graphs, {program_store}) is None
    # Owned by nothing, the copy's store is a write of the kernel like any.
    assert cute_mma.write_beside_collective_matmul(graphs, set()) is None


def _draw_then_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The sum, behind a draw that nothing reads."""
    torch.rand_like(a)
    return a + b


def _add_a_draw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b + torch.rand_like(a)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def reduction_beside(
    a: torch.Tensor, w: torch.Tensor, other: torch.Tensor, statement: hl.constexpr
) -> torch.Tensor:
    """The gated product with a statement beside the contraction that stores
    nothing: a reduce or a scan nothing reads, whose combine function draws
    and drops the draw; or an ``if`` around an assignment nothing reads, on
    a reduce or a scan whose combine function adds a draw, or on a draw of
    the root loop's own."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], _gated(acc, m, n))
        if statement == "unread reduce":
            hl.reduce(_draw_then_add, other[n], dim=0)
        elif statement == "unread scan":
            hl.associative_scan(_draw_then_add, other[n], dim=0)
        elif statement == "reduce under an if":
            bias = other[n.begin]
            if hl.reduce(_add_a_draw, other[n], dim=0) > 0:
                bias = bias + 1.0
        elif statement == "scan under an if":
            bias = other[n.begin]
            if hl.associative_scan(_add_a_draw, other[n], dim=0).sum() > 0:
                bias = bias + 1.0
        elif statement == "draw under an if":
            bias = other[n.begin]
            if torch.rand_like(other[n]).sum() > 0:
                bias = bias + 1.0
    return out


def _reduction_beside(statement: str) -> BoundKernel:
    other = torch.ones([512], dtype=torch.float32)
    return reduction_beside._bind_isolated((OPS.a, OPS.w, other, statement))


def _calls(bound: BoundKernel, graph_info_cls: type[GraphInfo]) -> list[Node]:
    """The call nodes in the kernel's graphs of one kind."""
    return [
        node
        for graph_info in bound.host_function.device_ir.graphs
        if isinstance(graph_info, graph_info_cls)
        for node in graph_info.graph.nodes
        if node.op == "call_function"
    ]


def _reductions(bound: BoundKernel) -> list[Node]:
    """The kernel's reduce and scan calls; the first argument of each is the
    id of its combine function's graph."""
    return [
        node
        for node in _calls(bound, GraphInfo)
        if node.target in (reduce_ops._reduce, scan_ops._associative_scan)
    ]


@pytest.mark.parametrize("statement", ["unread reduce", "unread scan"])
def test_draw_dropped_in_a_combine_function_leaves_no_node(statement: str) -> None:
    # A reduction nothing reads is no node of the device IR, and the draw its
    # combine function drops is no node of that function: the kernel is the
    # one without the statement, with its plan and its code.
    bound = _reduction_beside(statement)
    assert not _reductions(bound)
    assert not any(
        node.target is random_ops._rng_seed for node in _calls(bound, GraphInfo)
    )
    program_store, others = _writes(bound)
    assert not others
    graphs = bound.host_function.device_ir.graphs
    assert cute_mma.write_beside_collective_matmul(graphs, {program_store}) is None
    state = bound.config_spec.tcgen05
    assert state.search_enabled
    assert state.epilogue_decline is None
    plain = _reduction_beside("")
    default = bound.config_spec.default_config()
    assert default == plain.config_spec.default_config()
    code = bound.to_code(default)
    assert cute_epilogue.FRAGMENT_LOOP in code
    assert code == plain.to_code(default)


@pytest.mark.parametrize(
    "statement", ["reduce under an if", "scan under an if", "draw under an if"]
)
def test_draw_is_arithmetic_on_a_seed_when_the_planner_reads_it(statement: str) -> None:
    # A draw whose value is read is arithmetic on a seed, in a combine
    # function as in the root loop: no node of it is an effect.
    bound = _reduction_beside(statement)
    in_the_root = statement == "draw under an if"
    assert len(_reductions(bound)) == (not in_the_root)
    drawn_in = RootGraphInfo if in_the_root else HelperFunctionGraphInfo
    assert any(node.target is random_ops._rng_seed for node in _calls(bound, drawn_in))
    program_store, others = _writes(bound)
    assert not others
    graphs = bound.host_function.device_ir.graphs
    assert cute_mma.write_beside_collective_matmul(graphs, {program_store}) is None
    assert bound.config_spec.tcgen05.epilogue_decline is None


@pytest.mark.parametrize(
    "statement", ["reduce under an if", "scan under an if", "unread reduce"]
)
def test_impure_node_of_a_combine_function_is_an_effect_of_its_reduction(
    statement: str,
) -> None:
    # The combine functions of the root loop's reductions are read after its
    # statements.  The kernels of this module leave no impure node in one, so
    # the test plants an assertion: an effect beside the contraction where a
    # reduction of the kernel combines with the function, and none where
    # nothing reads the reduction, which then is no node.
    bound = _reduction_beside(statement)
    graphs = bound.host_function.device_ir.graphs
    program_store, _ = _writes(bound)
    (combine,) = (info for info in graphs if isinstance(info, HelperFunctionGraphInfo))
    reductions = _reductions(bound)
    assert [node.args[0] for node in reductions] == (
        [] if statement == "unread reduce" else [combine.graph_id]
    )
    assert cute_mma.write_beside_collective_matmul(graphs, {program_store}) is None
    operand = next(iter(combine.graph.nodes))
    (output,) = (node for node in combine.graph.nodes if node.op == "output")
    # In front of ``output``, where a live reduction executes it.
    with combine.graph.inserting_before(output):
        planted = combine.graph.call_function(
            torch.ops.aten._assert_async.default, (operand,)
        )
    beside = cute_mma.write_beside_collective_matmul(graphs, {program_store})
    assert beside is (planted if reductions else None)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def spelled(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    kept: torch.Tensor,
    other: torch.Tensor,
    program: hl.constexpr,
    load: hl.constexpr,
    store: hl.constexpr,
) -> torch.Tensor:
    """The scaled product: gated (``program`` "gate"; with a copy of the
    kernel's own beside it, "gate and copy") or stored at full width
    ("value").  ``load`` and ``store`` spell the rows of its side load and of
    its stores by the tile (``x[e, m]``) or by its index (``x[e, m.index]``)."""
    if program == "value":
        out = torch.empty(
            [a.shape[0], a.shape[1], w.shape[2]], dtype=a.dtype, device=a.device
        )
    else:
        out = torch.empty(
            [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
        )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        if load == "tile":
            scale = row_scale[e, m]
        else:
            scale = row_scale[e, m.index]
        value = (acc * scale.unsqueeze(1)) * post[e]
        if program == "value":
            if store == "tile":
                out[e, m, n] = value.to(torch.bfloat16)
            else:
                out[e, m.index, n.index] = value.to(torch.bfloat16)
        else:
            cols = n.begin // 2 + hl.arange(n.block_size // 2)
            if store == "tile":
                hl.store(out, [e, m, cols], _gated(value, m, n))
            else:
                hl.store(out, [e, m.index, cols], _gated(value, m, n))
            if program == "gate and copy":
                if store == "tile":
                    kept[n] = other[n]
                else:
                    kept[n.index] = other[n.index]
    return out


def _generated(bound: BoundKernel, config: helion.Config) -> list[str]:
    """The statements ``bound`` generates for ``config``, without the
    comments, which quote the kernel's source; or the kind of its refusal."""
    try:
        code = bound.to_code(config)
    except (exc.BackendUnsupported, exc.InvalidConfig) as error:
        return [type(error).__name__]
    return [line for line in code.splitlines() if not line.lstrip().startswith("#")]


@pytest.mark.parametrize(
    ("program", "decline"),
    [("gate", None), ("value", "E-LIMIT"), ("gate and copy", "E-REGION")],
)
def test_tile_index_subscript_is_the_tile(program: str, decline: str | None) -> None:
    # The planner's preflight reads the device IR before a ``tile.index``
    # subscript of a load or store is rewritten to its tile
    # (``device_ir.remove_unnecessary_tile_index``).  ``x[e, m.index]`` is
    # what ``x[e, m]`` is there: the same candidate or the same decline, with
    # the same default, seeds and code, however the side load and the stores
    # are spelled.  No spelling passes a gate that refuses the other.
    kept = torch.empty([512], dtype=torch.int32)
    args = (*SCALED, kept, torch.empty_like(kept), program)
    by_tile = spelled._bind_isolated((*args, "tile", "tile"))
    state = by_tile.config_spec.tcgen05
    assert state.search_enabled == (decline is None)
    if decline is not None:
        assert state.epilogue_decline is not None
        assert state.epilogue_decline.code == decline
    default = by_tile.config_spec.default_config()
    for load, store in (("index", "tile"), ("tile", "index"), ("index", "index")):
        bound = spelled._bind_isolated((*args, load, store))
        other = bound.config_spec.tcgen05
        assert other.search_enabled == state.search_enabled
        if decline is not None:
            assert other.epilogue_decline is not None
            assert other.epilogue_decline.code == decline
            assert other.epilogue_decline.message == state.epilogue_decline.message
        assert bound.config_spec.default_config() == default
        assert list(bound.config_spec.compiler_seed_configs) == list(
            by_tile.config_spec.compiler_seed_configs
        )
        for config in (default, NATIVE):
            assert _generated(bound, config) == _generated(by_tile, config)


def test_tunable_named_like_a_tcgen05_option_is_not_one() -> None:
    # The options are the ``tcgen05_`` keys the backend registers, in
    # whichever key table; a kernel's own tunable of such a name is none.
    registered = CUTE_CONFIG_KEYS | CUTE_DEBUG_KEYS
    for key in registered:
        assert names_tcgen05_option({key: None}) == key.startswith("tcgen05_")
    assert not names_tcgen05_option({"block_sizes": [16, 16, 16], "tcgen05_a_scale": 4})
    # A declined kernel's note is for configs that name an option.
    state = cute_epilogue.dist_value._bind_isolated(SCALED).config_spec.tcgen05
    assert state.epilogue_decline_note({"tcgen05_a_scale": 4}) == ""
    assert "E-LIMIT" in state.epilogue_decline_note({"tcgen05_ab_stages": 2})
