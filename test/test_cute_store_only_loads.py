"""Packet loads whose masked-off lanes no store writes (``store_only_loads``).

A load whose value reaches only stores of the same tiles, through
``PointwiseLowering`` ops and ``None``/``:`` views, needs no zero for its
masked-off lanes: its packet lanes render without the per-lane select (a
bool byte keeps its compare against zero).  Any other consumer (``torch.where``
among them, a limitation of the analysis), a store of other tiles at the
value's position, or an ``extra_mask`` keeps it.

In a looped reduction's lanes the ``_mask_to`` ahead of a reduction is such a
consumer too, ``torch.where`` is followed, and an ``extra_mask`` that the
condition of a ``torch.where`` taking the value repeats is replaced there
(``reduction_lane_fill_is_dead``): the packet lanes of a LayerNorm over a
``cat`` render without selects.  The negative cases keep the select in every
sweep of the reduction: a load a sum reads directly, one whose fill a later
sweep observes (an atomic of every lane), one whose sweep makes several
trips over the reduction's bounds mask, a ``where`` on another mask and a
gathered row past the tensor's end.  Under ``cute_exact_division`` a dividend
from a packet that lost its select keeps the plain division, as the select
kept it (``CuteLaneState.unselected_packets``).
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.store_only_loads import _same_value
from helion._compiler.cute.store_only_loads import load_fill_is_dead
from helion._compiler.cute.store_only_loads import reduction_lane_fill_is_dead
from helion._compiler.cute.store_only_loads import rolled_reduction_copies
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl
from helion.language._tracing_ops import _for_loop
from helion.language.memory_ops import load

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def scale_columns(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        scaled = x[tile_m, tile_n].float() * w[tile_n].float()[None, :]
        out[tile_m, tile_n] = scaled.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scale_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        row = x[tile_m, tile_n].float()
        out[tile_m, tile_n] = (row * 2.0).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scale_and_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        row = x[tile_m, tile_n].float()
        out[tile_m, tile_n] = (row * 2.0).to(x.dtype)
        sums[tile_m] = row.sum(-1)
    return out, sums


@helion.kernel(backend="cute", static_shapes=True)
def scale_grid_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[i, tile_n] = x[i, tile_n] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scale_tile_begin_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = tile_m.begin
        for tile_n in hl.tile(x.size(1)):
            out[row, tile_n] = x[row, tile_n] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True)
def rebound_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_n, tile_m] = x[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def copy_across_shared_block_sizes(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(x.size(0))
    for tile_a in hl.tile(x.size(0), block_size=block):
        for tile_b in hl.tile(out.size(0), block_size=block):
            out[tile_b] = x[tile_a]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def transpose_shared_block_sizes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(x.size(0))
    for tile_m in hl.tile(x.size(0), block_size=block):
        for tile_n in hl.tile(x.size(1), block_size=block):
            out[tile_n, tile_m] = x[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def masked_copy(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = hl.load(
            x, [tile_m, tile_n], extra_mask=keep[tile_m, tile_n]
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def select_values(m: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = torch.where(
            m[tile_m, tile_n], x[tile_m, tile_n], y[tile_m, tile_n]
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def bool_to_float(m: torch.Tensor) -> torch.Tensor:
    out = torch.empty(m.size(), dtype=torch.float32, device=m.device)
    for tile_m, tile_n in hl.tile(m.size()):
        out[tile_m, tile_n] = m[tile_m, tile_n].float()
    return out


@helion.kernel(backend="cute", static_shapes=True)
def bool_rows_to_float(m: torch.Tensor) -> torch.Tensor:
    out = torch.empty(m.size(), dtype=torch.float32, device=m.device)
    for i in hl.grid(m.size(0)):
        for tile_n in hl.tile(m.size(1)):
            out[i, tile_n] = m[i, tile_n].float()
    return out


@helion.kernel(backend="cute", static_shapes=True)
def copy_and_accumulate(x: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        value = x[tile_m, tile_n]
        out[tile_m, tile_n] = value
        hl.atomic_add(acc, [tile_m, tile_n], value.float())
    return out


_BF16 = torch.bfloat16
# 1000 columns: the 1024-wide tile masks its last 24 lanes.
_PACKET_CONFIG = helion.Config(
    block_sizes=[1, 1024], num_threads=[0, 128], cute_vector_widths=[1, 8]
)


def _dead_fills(kernel: object, args: tuple[object, ...]) -> dict[str, bool]:
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    verdicts: dict[str, bool] = {}
    with bound.env, bound.host_function:
        for graph in bound.host_function.device_ir.graphs:
            for node in graph.graph.find_nodes(op="call_function", target=load):
                tensor = node.args[0]
                assert isinstance(tensor, torch.fx.Node)
                verdicts[tensor.name] = verdicts.get(
                    tensor.name, True
                ) and load_fill_is_dead(node)
    return verdicts


def test_only_same_tile_stores_make_a_fill_dead() -> None:
    with cpu_target():
        x = torch.empty(8, 1000, dtype=_BF16)
        # Both operands reach only the store, the row vector through [None, :].
        assert _dead_fills(scale_columns, (x, torch.empty(1000, dtype=_BF16))) == {
            "x": True,
            "w": True,
        }
        # The same scaled row with and without a sum, which reads every lane
        # of the row.
        assert _dead_fills(scale_rows, (x,)) == {"x": True}
        assert _dead_fills(scale_and_sum, (x,)) == {"x": False}
        # An ``hl.grid`` index is a scalar without a mask, like an integer,
        # and so is ``tile.begin`` (``_cute_is_tile_scalar``).
        assert _dead_fills(scale_grid_rows, (x,)) == {"x": True}
        assert _dead_fills(scale_tile_begin_rows, (x,)) == {"x": True}
        # Lane (i, j) of the load is stored under the masks of (j, i).
        square = torch.empty(64, 64, dtype=_BF16)
        assert _dead_fills(rebound_store, (square,)) == {"x": False}
        # Tiles of one ``hl.register_block_size`` share one block id, which
        # no subscript tells apart (``_shared_blocks``): over 60 and 64
        # elements, lanes 60..63 of the load would be masked off and stored,
        # and a transpose stores lane (i, j) under the masks of (j, i) again.
        assert _dead_fills(
            copy_across_shared_block_sizes,
            (torch.empty(60, dtype=_BF16), torch.empty(64, dtype=_BF16)),
        ) == {"x": False}
        assert _dead_fills(transpose_shared_block_sizes, (square,)) == {"x": False}
        # An extra_mask load's zero is its documented value, and a load used
        # as a mask is no stored value.
        keep = torch.empty(8, 1000, dtype=torch.bool)
        assert _dead_fills(masked_copy, (x, keep)) == {"x": False, "keep": False}
        # A limitation: ``torch.where`` is an ``AtenLowering``, which the
        # analysis does not follow, though its inputs' zeros are as dead as
        # a pointwise op's; a masked fill keeps every select.
        assert _dead_fills(select_values, (keep, x, x)) == {
            "m": False,
            "x": False,
            "y": False,
        }


def _packet_lanes(
    kernel: object, args: tuple[object, ...], **knobs: object
) -> list[str]:
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    config = helion.Config(**_PACKET_CONFIG.config, **knobs)
    code = bound.to_code(bound.config_spec.normalized_config(config))
    return [
        line.strip()
        for line in code.splitlines()
        if "_tile_unroll_vec_" in line and "bitcast" in line
    ]


def test_store_only_packet_lanes_render_without_select() -> None:
    with cpu_target():
        x = torch.empty(8, 1000, dtype=_BF16)
        lanes = _packet_lanes(
            scale_columns,
            (x, torch.empty(1000, dtype=_BF16)),
            cute_pair_lane_math=False,
        )
        assert len(lanes) == 2
        assert not any(" if " in lane for lane in lanes), lanes
        # The analysis does not model atomics and fails closed on them: that
        # lane keeps its select.
        (lane,) = _packet_lanes(copy_and_accumulate, (x, torch.empty(8, 1000)))
        assert lane.endswith("if mask_1 else cutlass.BFloat16(0)"), lane


def test_store_only_bool_lanes_keep_their_compare() -> None:
    # The packet lane is the whole value of a dead fill: only the select
    # goes, and a bool byte is compared against zero as in every bool load.
    # The top-level tile defers its packet until the grid's body is wrapped;
    # the tile loop inside ``hl.grid`` emits it in place.
    with cpu_target():
        m = torch.empty(8, 1000, dtype=torch.bool)
        for kernel, config in (
            (bool_to_float, _PACKET_CONFIG),
            (
                bool_rows_to_float,
                helion.Config(
                    block_sizes=[1024], num_threads=[128], cute_vector_widths=[1, 8]
                ),
            ),
        ):
            bound = cpu_bind(kernel, (m,))  # pyrefly: ignore[bad-argument-type]
            code = bound.to_code(bound.config_spec.normalized_config(config))
            lanes = [
                line.strip()
                for line in code.splitlines()
                if "_tile_unroll_vec_" in line and ">> 8 *" in line
            ]
            assert lanes, code
            for lane in lanes:
                assert lane.endswith("& 255) != cutlass.Uint8(0)"), lane


@helion.kernel(backend="cute", static_shapes=True)
def cat_layer_norm(
    cls: torch.Tensor,
    patches: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    summed: torch.Tensor,
    out: torch.Tensor,
) -> None:
    # The form helion.inductor gives a token ``cat`` ahead of a LayerNorm:
    # each part loads under its own mask and a ``where`` picks the part.
    batch, tokens, width = summed.size()
    for tile_b, tile_t in hl.tile([batch, tokens]):
        first = (tile_t.index < 1)[:, None]
        later = (tile_t.index >= 1)[:, None]
        head = torch.where(first, cls[:].float(), 0.0)
        row = (-1) + tile_t.index + (tokens - 1) * tile_b.index.reshape([tile_b, 1])
        rest = hl.load(patches, [row, slice(None)], extra_mask=later).float()
        body = torch.where(later, rest, 0.0)
        x = torch.where(first, head, body) + pos[tile_t, :].float()
        summed[tile_b, tile_t, :] = x.to(summed.dtype)
        d = x - (torch.sum(x, -1) / width)[:, :, None]
        var = torch.sum(d * d, -1) / width
        y = d * torch.rsqrt(var + 1e-6)[:, :, None] * weight[:].float()
        out[tile_b, tile_t, :] = y.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def cat_layer_norm_other_mask(
    cls: torch.Tensor,
    patches: torch.Tensor,
    summed: torch.Tensor,
    out: torch.Tensor,
) -> None:
    # The ``where`` after the patch load tests another mask than the load's.
    batch, tokens, width = summed.size()
    for tile_b, tile_t in hl.tile([batch, tokens]):
        first = (tile_t.index < 1)[:, None]
        later = (tile_t.index >= 1)[:, None]
        row = (-1) + tile_t.index + (tokens - 1) * tile_b.index.reshape([tile_b, 1])
        rest = hl.load(patches, [row, slice(None)], extra_mask=later).float()
        x = torch.where(first, cls[:].float(), rest)
        summed[tile_b, tile_t, :] = x.to(summed.dtype)
        d = x - (torch.sum(x, -1) / width)[:, :, None]
        out[tile_b, tile_t, :] = d.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def cat_layer_norm_recomputed_mask(
    cls: torch.Tensor,
    patches: torch.Tensor,
    summed: torch.Tensor,
    out: torch.Tensor,
) -> None:
    # The ``where`` tests the load's mask spelled again: two ``tile.index >=
    # 1`` nodes of one tile, one value.
    batch, tokens, width = summed.size()
    for tile_b, tile_t in hl.tile([batch, tokens]):
        first = (tile_t.index < 1)[:, None]
        row = (-1) + tile_t.index + (tokens - 1) * tile_b.index.reshape([tile_b, 1])
        later = (tile_t.index >= 1)[:, None]
        rest = hl.load(patches, [row, slice(None)], extra_mask=later).float()
        body = torch.where((tile_t.index >= 1)[:, None], rest, 0.0)
        x = torch.where(first, cls[:].float(), body)
        summed[tile_b, tile_t, :] = x.to(summed.dtype)
        d = x - (torch.sum(x, -1) / width)[:, :, None]
        out[tile_b, tile_t, :] = d.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def cat_layer_norm_past_end(
    patches: torch.Tensor, summed: torch.Tensor, out: torch.Tensor
) -> None:
    # Row ``t + (tokens - 1) * b`` reaches row ``batch * (tokens - 1)``, one
    # past the patches' end: its ``index < size`` term is not implied.
    batch, tokens, width = summed.size()
    for tile_b, tile_t in hl.tile([batch, tokens]):
        later = (tile_t.index < tokens - 1)[:, None]
        row = tile_t.index + (tokens - 1) * tile_b.index.reshape([tile_b, 1])
        rest = hl.load(patches, [row, slice(None)], extra_mask=later).float()
        x = torch.where(later, rest, 0.0)
        summed[tile_b, tile_t, :] = x.to(summed.dtype)
        d = x - (torch.sum(x, -1) / width)[:, :, None]
        out[tile_b, tile_t, :] = d.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def layer_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        row = x[tile_m, :].float()
        d = row - (torch.sum(row, -1) / n)[:, None]
        var = torch.sum(d * d, -1) / n
        y = d * torch.rsqrt(var + 1e-6)[:, None] * weight[:].float()
        out[tile_m, :] = y.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def layer_norm_sliced(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # layer_norm with its row stored through ``0:n``.
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        row = x[tile_m, :].float()
        d = row - (torch.sum(row, -1) / n)[:, None]
        var = torch.sum(d * d, -1) / n
        y = d * torch.rsqrt(var + 1e-6)[:, None] * weight[:].float()
        out[tile_m, 0:n] = y.to(x.dtype)
    return out


# 48 columns over a rolled 64-lane chunk: the lanes past 48 are masked off.
_WIDTH = 48
_LOOPED_CAT_CONFIG = helion.Config(
    block_sizes=[2, 4],
    num_threads=[0, 0, 4],
    reduction_loops=[64],
    cute_vector_widths=[16, 1, 1],
)
_LOOPED_ROW_CONFIG = helion.Config(
    block_sizes=[2],
    num_threads=[0, 4],
    reduction_loops=[64],
    cute_vector_widths=[16, 1],
)


def _cat_args(kernel: object) -> tuple[torch.Tensor, ...]:
    batch, tokens = 4, 9
    row = torch.empty(_WIDTH, dtype=_BF16)
    patches = torch.empty(batch * (tokens - 1), _WIDTH, dtype=_BF16)
    outs = [torch.empty(batch, tokens, _WIDTH, dtype=_BF16) for _ in range(2)]
    if kernel is cat_layer_norm:
        return (row, patches, torch.empty(tokens, _WIDTH, dtype=_BF16), row, *outs)
    if kernel in (cat_layer_norm_other_mask, cat_layer_norm_recomputed_mask):
        return (row, patches, *outs)
    return (patches, *outs)


def _reduction_dead_fills(kernel: object, args: tuple[object, ...]) -> dict[str, bool]:
    """Each tensor's verdict, over its loads in every pass of the rolled
    reduction."""
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    verdicts: dict[str, bool] = {}
    with bound.env, bound.host_function:
        graphs = bound.host_function.device_ir.graphs
        for graph in graphs:
            for node in graph.graph.find_nodes(op="call_function", target=load):
                tensor = node.args[0]
                assert isinstance(tensor, torch.fx.Node)
                verdicts[tensor.name] = verdicts.get(
                    tensor.name, True
                ) and reduction_lane_fill_is_dead(node, graphs)
    return verdicts


def _reduction_lanes(
    kernel: object, args: tuple[object, ...], config: helion.Config
) -> list[str]:
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    code = bound.to_code(bound.config_spec.normalized_config(config))
    return [
        line.strip()
        for line in code.splitlines()
        if ("_unroll_vec_" in line or "_fuse_cache_" in line) and "bitcast" in line
    ]


def test_masked_reduction_inputs_make_a_fill_dead() -> None:
    with cpu_target():
        # The cls row and the positions reach the stores and the sums'
        # ``_mask_to`` through ``where`` and arithmetic; the patches' extra
        # mask is the condition of the ``where`` that takes them.
        assert _reduction_dead_fills(cat_layer_norm, _cat_args(cat_layer_norm)) == {
            "cls": True,
            "patches": True,
            "pos": True,
            "weight": True,
        }
        # A ``where`` on another mask leaves the lanes the extra mask turns
        # off in the value the stores write.
        assert _reduction_dead_fills(
            cat_layer_norm_other_mask, _cat_args(cat_layer_norm_other_mask)
        ) == {"cls": True, "patches": False}
        # The same mask spelled twice (two nodes, one value) is the load's
        # extra mask all the same (``_same_value``).
        assert _reduction_dead_fills(
            cat_layer_norm_recomputed_mask, _cat_args(cat_layer_norm_recomputed_mask)
        ) == {"cls": True, "patches": True}
        # A sum reads the row directly: its zero is the sum's padding (the
        # ``_mask_to`` went, as the fill is the sum's identity).
        row = torch.empty(8, _WIDTH, dtype=_BF16)
        weight = torch.empty(_WIDTH, dtype=_BF16)
        assert _reduction_dead_fills(layer_norm, (row, weight)) == {
            "x": False,
            "weight": True,
        }
        # The store's ``:`` names the block of the dim's extent: none where
        # that extent is also the rows' (48 rows of 48), nor for ``0:n``.
        square = torch.empty(_WIDTH, _WIDTH, dtype=_BF16)
        assert _reduction_dead_fills(layer_norm, (square, weight)) == {
            "x": False,
            "weight": False,
        }
        assert _reduction_dead_fills(layer_norm_sliced, (row, weight)) == {
            "x": False,
            "weight": False,
        }


def test_one_value_is_a_view_of_the_same_operands() -> None:
    # ``_same_value`` reads two views of the same operands as one value,
    # through their argument lists, and nothing else.
    graph = torch.fx.Graph()
    x, n = graph.placeholder("x"), graph.placeholder("n")
    view = torch.ops.aten.view.default
    flat = [graph.call_function(view, (x, [6])) for _ in range(2)]
    a, b = (graph.call_function(view, (inner, [2, 3])) for inner in flat)
    assert _same_value(a, b, [])
    assert not _same_value(a, graph.call_function(view, (flat[0], [3, 2])), [])
    assert not _same_value(a, graph.call_function(view, (flat[0], [n, 3])), [])
    assert not _same_value(a, x, [])


def test_dead_reduction_packet_lanes_render_without_select() -> None:
    with cpu_target():
        lanes = _reduction_lanes(
            cat_layer_norm, _cat_args(cat_layer_norm), _LOOPED_CAT_CONFIG
        )
        assert len(lanes) >= 4, lanes
        # The patches' gathered row stays inside the patches on every lane
        # the tile masks admit (``gathered_bounds``), so its ``index <
        # size`` term needs no zero either.
        assert not any(" if " in lane for lane in lanes), lanes
        (lane, *_) = [
            lane
            for lane in _reduction_lanes(
                cat_layer_norm_past_end,
                _cat_args(cat_layer_norm_past_end),
                _LOOPED_CAT_CONFIG,
            )
            if " if " in lane
        ]
        assert "< 32" in lane, lane
        # The first sweep's sum reads the row, so its lane keeps its select,
        # and so do the second and third sweeps' lanes of the row, though
        # they reach only a ``_mask_to`` and the store: every sweep then
        # computes the same values from the row (``rolled_reduction_copies``).
        # The weight's lanes reach only the store.  (One lane per V-loop
        # body: ``cute_pair_lane_math`` off.)
        row_lanes = _reduction_lanes(
            layer_norm,
            (torch.empty(8, _WIDTH, dtype=_BF16), torch.empty(_WIDTH, dtype=_BF16)),
            helion.Config(**_LOOPED_ROW_CONFIG.config, cute_pair_lane_math=False),
        )
        selected = [lane for lane in row_lanes if " if " in lane]
        assert len(selected) == len(row_lanes) - 1, row_lanes
        assert all(
            lane.endswith("if mask_1 else cutlass.BFloat16(0)") for lane in selected
        ), selected


@helion.kernel(backend="cute", static_shapes=True)
def atomic_in_a_later_sweep(
    x: torch.Tensor, acc: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The first sweep reads the row only through the max's ``_mask_to``; the
    # second adds every lane of it into ``acc``, a consumer the proof does
    # not model.
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].float()
        d = row - torch.amax(row, -1)[:, None]
        hl.atomic_add(acc, [tile_m, slice(None)], d)
        out[tile_m, :] = d.to(x.dtype)
    return out


def _scaled_row_sums(x: torch.Tensor) -> torch.Tensor:
    # The quotients reach the sum through its ``_mask_to`` and the second
    # sweep holds no store: the exact division can speculate it.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].float()
        out[tile_m] = torch.sum(row / torch.amax(row, -1)[:, None], -1)
    return out


scaled_row_sums = helion.kernel(backend="cute", static_shapes=True)(_scaled_row_sums)
scaled_row_sums_exact = helion.kernel(
    backend="cute", static_shapes=True, cute_exact_division=True
)(_scaled_row_sums)
# What ``cute_exact_division`` adds to a render that has no speculated
# quotient: the IEEE division of the compiled kernel.
_EXACT_DIVISION_OPTION = ", cute_compile_options='nvvm-options=-prec-div=1'"


def _rows_config(dtype: torch.dtype, lanes: int) -> helion.Config:
    """Two rows per block, 16-byte packets over ``lanes`` columns per trip,
    rolled by 64 columns."""
    width = 16 // dtype.itemsize
    return helion.Config(
        block_sizes=[2],
        num_threads=[0, lanes // width],
        reduction_loops=[64],
        cute_vector_widths=[width, 1],
    )


def _render(kernel: object, args: tuple[object, ...], config: helion.Config) -> str:
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    return bound.to_code(bound.config_spec.normalized_config(config))


def _lanes_of(code: str) -> list[str]:
    return [
        line.strip()
        for line in code.splitlines()
        if ("_unroll_vec_" in line or "_fuse_cache_" in line) and "bitcast" in line
    ]


def test_a_later_sweep_that_reads_the_lanes_keeps_their_select() -> None:
    with cpu_target():
        x = torch.empty(8, _WIDTH, dtype=_BF16)
        args = (x, torch.empty(8, _WIDTH), torch.empty_like(x))
        bound = cpu_bind(atomic_in_a_later_sweep, args)  # pyrefly: ignore
        with bound.env, bound.host_function:
            graphs = bound.host_function.device_ir.graphs
            verdicts = [
                reduction_lane_fill_is_dead(node, graphs)
                for info in graphs
                if isinstance(info, ReductionLoopGraphInfo)
                for node in info.graph.find_nodes(op="call_function", target=load)
                if node.args[0].name == "x"  # pyrefly: ignore[missing-attribute]
            ]
        # The first sweep alone would drop it, the second observes the fill.
        assert verdicts == [True, False], verdicts
        lanes = _lanes_of(
            _render(atomic_in_a_later_sweep, args, _rows_config(_BF16, 64))
        )
        # One lane of the first sweep and a pair of the second, whose adds are a
        # packet and whose words widen to fp32 (``widen_lane_words``).
        assert len(lanes) == 3, lanes
        assert lanes[0].endswith("if mask_1 else cutlass.BFloat16(0)")
        assert all(
            lane.endswith("if mask_1 else cutlass.Float32(0)") for lane in lanes[1:]
        )


def test_a_bounds_mask_of_several_trips_keeps_its_select() -> None:
    # One trip of 64 lanes over the 48 columns: the bounds mask is one value
    # per thread and the lanes go without it.  Two trips of 32: the mask
    # changes from trip to trip and the lanes keep it.
    with cpu_target():
        for dtype in (_BF16, torch.float32):
            x = torch.empty(8, _WIDTH, dtype=dtype)
            one_trip = _lanes_of(
                _render(scaled_row_sums, (x,), _rows_config(dtype, 64))
            )
            two_trips = _lanes_of(
                _render(scaled_row_sums, (x,), _rows_config(dtype, 32))
            )
            assert one_trip and not any(" if " in lane for lane in one_trip), one_trip
            assert two_trips and all(" if mask_1 " in lane for lane in two_trips), (
                two_trips
            )


def test_unselected_packets_keep_the_plain_exact_division() -> None:
    """A dividend from a packet that lost its select is what the select
    marked for the exact division: the masked-off lanes hold the anchor's
    bytes, a value the speculated quotient's window test must not see.  The
    render under ``cute_exact_division`` is then the plain render, as it was
    with the select, while on an exact axis the same sweep speculates."""
    with cpu_target():
        for dtype in (_BF16, torch.float32):
            config = _rows_config(dtype, 64)
            x = torch.empty(8, _WIDTH, dtype=dtype)
            exact = _render(scaled_row_sums_exact, (x,), config)
            lanes = _lanes_of(exact)
            assert lanes and not any(" if " in lane for lane in lanes), lanes
            assert _EXACT_DIVISION_OPTION in exact
            assert exact.replace(_EXACT_DIVISION_OPTION, "") == _render(
                scaled_row_sums, (x,), config
            )
            x = torch.empty(8, 64, dtype=dtype)
            assert "_cute_exact_div_" in _render(scaled_row_sums_exact, (x,), config)
        # One-byte rows keep their per-element loads in a reduction's lanes
        # (no packet, so no packet that loses its select): the render is as
        # before, selects and plain division.
        x = torch.empty(8, _WIDTH, dtype=torch.int8)
        config = helion.Config(
            block_sizes=[2],
            num_threads=[0, 8],
            reduction_loops=[64],
            cute_vector_widths=[8, 1],
        )
        exact = _render(scaled_row_sums_exact, (x,), config)
        assert "_unroll_vec_" not in exact
        assert ".load() if mask_1 else cutlass.Int8(0)" in exact
        assert exact.replace(_EXACT_DIVISION_OPTION, "") == _render(
            scaled_row_sums, (x,), config
        )


@helion.kernel(backend="cute", static_shapes=True, cute_exact_division=True)
def _scaled_sums_of_picked_rows(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    out = torch.empty([ids.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(ids.size(0)):
        row = x[ids[tile_m], :].float()
        out[tile_m] = torch.sum(row / torch.amax(row, -1)[:, None], -1)
    return out


@pytest.mark.parametrize("guarded", [False, True])
def test_the_zeros_of_a_predicated_packet_are_a_select(guarded: bool) -> None:
    # They would send the last threads of every row through the loop twice.
    config = _rows_config(torch.float32, 64)
    config.config["cute_guarded_lanes"] = guarded
    with cpu_target():
        args = torch.empty(8, _WIDTH), torch.empty(8, dtype=torch.int32)
        code = _render(_scaled_sums_of_picked_rows, args, config)
    assert ("_cute_load_v16b_if(x.iterator" in code) is guarded
    assert "_cute_exact_div_" not in code


def test_rolled_reduction_copies_hold_the_load_and_its_sweeps() -> None:
    """The copies of a load in a rolled reduction are its loads in the
    sweeps the graph running it runs: the root graph is one object under
    the two descriptors rolling gives it, and it runs the three sweeps of
    the cat LayerNorm (the loop graphs left from the default roll are run by
    no graph).  The load itself is always among them, also when its tensor
    argument is no ``_host_tensor`` (the name alone then matches)."""
    with cpu_target():
        bound = cpu_bind(  # pyrefly: ignore[bad-argument-type]
            cat_layer_norm, _cat_args(cat_layer_norm)
        )
        with bound.env, bound.host_function:
            graphs = bound.host_function.device_ir.build_codegen_graphs(
                bound.config_spec.normalized_config(_LOOPED_CAT_CONFIG)
            )
            roots = [
                info for info in graphs if not isinstance(info, ReductionLoopGraphInfo)
            ]
            assert len(roots) == 2 and roots[0].graph is roots[1].graph
            run = {
                loop.args[0]
                for loop in roots[0].graph.find_nodes(
                    op="call_function", target=_for_loop
                )
            }
            sweeps = [
                info
                for info in graphs
                if isinstance(info, ReductionLoopGraphInfo) and info.graph_id in run
            ]
            assert len(sweeps) == 3, [info.graph_id for info in graphs]
            for info in sweeps:
                for node in info.graph.find_nodes(op="call_function", target=load):
                    copies = rolled_reduction_copies(node, graphs)
                    assert copies and copies[0] is node
                    reads = 1 if node.args[0].name == "weight" else 3  # pyrefly: ignore
                    assert len(copies) == reads, (node.name, len(copies))
                    assert {copy.graph for copy in copies} <= {
                        sweep.graph for sweep in sweeps
                    }
            node = sweeps[0].graph.find_nodes(op="call_function", target=load)[0]
            with sweeps[0].graph.inserting_before(node):
                other = sweeps[0].graph.placeholder("other")
            node.args = (other, *node.args[1:])
            copies = rolled_reduction_copies(node, graphs)
            assert copies and copies[0] is node and len(copies) == 3, copies
