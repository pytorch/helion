"""A cross-thread reduce that ``hoist_warp_reduce`` leaves in a constexpr
V-loop combines one V lane of every thread: a partial of the reduction over
the loop's block.  Values the same in every lane and later reduces may fold
the partials; per-element values computed from one may not, and such a
config is refused (``_per_lane_reduce_escape``)."""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_read_writes import HELION_VEC_LANE_OF_ATTR
from helion._compiler.cute.fold_lane_reductions import fold_site_identity
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _hoist(src: str) -> str:
    body = hoist_warp_reduce_from_vloop(ast.parse(textwrap.dedent(src)).body)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_a_partial_stored_per_element_is_refused() -> None:
    """``v - v.sum()``: each element would be stored minus one lane's sum."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        d = v - s
        vals.append(d)
    """
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        _hoist(src)


def test_a_partial_carried_across_the_lanes_is_refused() -> None:
    """A carry updated in every lane with one lane's sum adds the partials
    where the program adds the whole sum once per element."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        acc = acc + cute.math.exp(v) + s
    """
    with pytest.raises(exc.BackendUnsupported, match="acc carries one V lane"):
        _hoist(src)


def test_a_reduce_in_a_branch_of_the_lane_body_is_refused() -> None:
    """A branch around a reduce of the lane's element writes values that mix
    the two; the check does not look into it and refuses the loop."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        acc_copy = acc
        v = cutlass.Float32(_v0[vec_lane_1])
        if beta:
            acc = acc_copy + cute.math.exp(v)
        else:
            s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
            acc = acc_copy + s
    """
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        _hoist(src)


def test_partials_folded_by_later_reduces_and_lane_uniform_merges_stay() -> None:
    """Welford over a chunk per V lane: the centered squares fold into the
    second reduce and the merge reads values the same in every lane, so the
    loop stays as it is (the count's Int64 reduce input keeps the hoist out,
    as in the emitted Welford of test_cute_sibling_layout_safety.py)."""
    src = textwrap.dedent(
        """
        for vec_lane_1 in cutlass.range_constexpr(4):
            chunk = cutlass.Float32(_v0[vec_lane_1])
            valid = cutlass.Int32(lane_base + vec_lane_1 < n)
            n_c = cutlass.Int64(cute.arch.warp_reduction_sum(cutlass.Int64(valid), threads_in_group=4))
            total = cutlass.Float32(cute.arch.warp_reduction_sum(chunk, threads_in_group=4))
            mean_c = total / cutlass.Float32(n_c)
            centered = chunk - mean_c
            square = centered * centered
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=4))
            delta = mean_c - mean
            count = cnt + cutlass.Float32(n_c)
            mean = mean + delta * cutlass.Float32(n_c) / count
            m2 = m2 + m2_c + delta * delta * cnt * cutlass.Float32(n_c) / count
            cnt = count
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


@helion.kernel(backend="cute", static_shapes=True)
def _center_rows(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = v - v.sum(-1, keepdim=True)
    return out


@pytest.mark.parametrize("vector", [1, 4])
def test_a_tile_sum_read_per_element_is_not_split_by_vector_lanes(vector: int) -> None:
    """Four threads hold a 16-column tile: as a lane loop (one element per
    lane) the sum is complete before its elements read it; as four vector
    lanes the reduce would stay in the V-loop and sum 4 of the 16."""
    x = torch.empty(64, 64, dtype=torch.float32)
    config = helion.Config(
        block_sizes=[16, 1], num_threads=[4, 1], cute_vector_widths=[vector, 1]
    )
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_center_rows, (x,))
        config = bound.config_spec.normalized_config(config)
        if vector == 1:
            assert "warp_reduction_sum(sum_1_lane_acc" in bound.to_code(config)
            return
        with pytest.raises(exc.BackendUnsupported, match="vector lane loop"):
            bound.to_code(config)


# A V-loop of ``unfoldable_vec_lanes`` (it reduces another block as well, one
# output element per lane) that keeps a reduction over its own block (a call
# recorded as a fold site of its lane variable: the same reduce of the same
# value, ``fold_site_identity``) is refused, without an analysis of what it
# computes.  On the other side of either condition the loop is what it is
# without the refusal: an unfoldable loop is left alone, a foldable one is
# hoisted (or checked) as any V-loop.
_OWN_BLOCK_LOOP = """
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
    acc = acc + s
"""
# The recorded site: the loop's own reduce; the same reduce of another value
# (a reduction of that shape over another block); another reduce.
_OWN_BLOCK_SITES = {
    "kept": "cute.arch.warp_reduction_sum(v, threads_in_group=32)",
    "same_shape_other_value": "cute.arch.warp_reduction_sum(w, threads_in_group=32)",
    "another": "cute.arch.warp_reduction_max(w, threads_in_group=16)",
}


def _hoist_own_block(
    src: str,
    unfoldable: set[str],
    sites: dict[str, set[tuple[str, str]]],
    lanes: dict[str, str] | None = None,
) -> str:
    """``hoist_warp_reduce_from_vloop`` of ``src`` with the V-loops named in
    ``unfoldable`` unfoldable and the fold sites ``sites`` recorded; the
    loops named in ``lanes`` are marked as walking that lane variable."""
    body = ast.parse(textwrap.dedent(src)).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.target.id in (lanes or {}):
                setattr(node, HELION_VEC_LANE_OF_ATTR, (lanes or {})[node.target.id])
    hoisted = hoist_warp_reduce_from_vloop(
        body, unfoldable_vec_lanes=unfoldable, own_block_sites=sites
    )
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


@pytest.mark.parametrize("site", [*_OWN_BLOCK_SITES, "none"])
@pytest.mark.parametrize("unfoldable", [True, False], ids=["unfoldable", "foldable"])
def test_an_unfoldable_loop_that_keeps_an_own_block_reduction_is_refused(
    unfoldable: bool, site: str
) -> None:
    lanes = {"vec_lane_1"} if unfoldable else set()
    sites = {fold_site_identity(_OWN_BLOCK_SITES[site])} if site != "none" else set()
    if unfoldable and site == "kept":
        with pytest.raises(exc.BackendUnsupported, match="own block left in the loop"):
            _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {"vec_lane_1": sites})
        return
    # As without a recorded site: left alone when unfoldable, else V-folded.
    code = _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {"vec_lane_1": sites})
    assert code == _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {})
    assert ("_helion_vfold_acc" in code) == (not unfoldable)


# The loop under a statement whose bodies the hoist does not walk: refused
# there too, and left alone where the recorded site is another value's.
_ENCLOSING = {
    "while": ("while flag:\n{loop}\n    flag = False", "    "),
    "try": ("try:\n{loop}\nexcept Exception:\n    pass", "    "),
    "match": ("match flag:\n    case True:\n{loop}", "        "),
}


@pytest.mark.parametrize("site", ["kept", "same_shape_other_value"])
@pytest.mark.parametrize("enclosing", list(_ENCLOSING))
def test_an_own_block_loop_is_refused_wherever_it_stands(
    enclosing: str, site: str
) -> None:
    template, indent = _ENCLOSING[enclosing]
    loop = textwrap.indent(textwrap.dedent(_OWN_BLOCK_LOOP).strip(), indent)
    src = template.format(loop=loop)
    sites = {"vec_lane_1": {fold_site_identity(_OWN_BLOCK_SITES[site])}}
    if site == "kept":
        with pytest.raises(exc.BackendUnsupported, match="own block left in the loop"):
            _hoist_own_block(src, {"vec_lane_1"}, sites)
        return
    code = _hoist_own_block(src, {"vec_lane_1"}, sites)
    assert code == _hoist_own_block(src, {"vec_lane_1"}, {})
    assert "_helion_vfold_acc" not in code


def test_a_reduce_of_another_block_with_a_site_key_is_no_own_block_site() -> None:
    """Two loops of one lane variable: the first, foldable, keeps its own
    block's sum of ``v`` (the recorded site); the second, unfoldable, a sum
    of the same shape of ``w`` over another block.  The second keeps no
    site: the code is the code without one, the first loop V-folded."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        acc = acc + s
    for vec_lane_2 in cutlass.range_constexpr(4):
        w = cutlass.Float32(_w0[vec_lane_2])
        t = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        (out.iterator + cutlass.Int32(lane_base + vec_lane_2)).store(t)
    """
    lanes = {"vec_lane_1": "lane_1", "vec_lane_2": "lane_1"}
    sites = {"lane_1": {fold_site_identity(_OWN_BLOCK_SITES["kept"])}}
    code = _hoist_own_block(src, {"vec_lane_2"}, sites, lanes)
    assert code == _hoist_own_block(src, {"vec_lane_2"}, {}, lanes)
    assert "_helion_vfold_acc" in code


# A count updated inside the V-loop runs once per lane where the program
# runs it once per tile: it stays the tile's extent, as it is judged against
# the extents before the statement, and a partial combined with it is
# refused.  Overwritten with a constant, it is no extent (accepted, as
# before).
_COUNT_UPDATED_IN_THE_LOOP = """
for tile_offset_1 in range(0, 16, 16):
    tile_end = cutlass.Int32(tile_offset_1 + 16)
    weight = cutlass.Float32(tile_end - tile_offset_1)
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        {update}
        mean_c = s / weight
        acc = acc + mean_c
        acc1 = acc1 + cutlass.Float32(cute.arch.warp_reduction_sum(v * v, threads_in_group=4))
"""


@pytest.mark.parametrize(
    ("update", "refused"),
    [
        ("weight = weight * 2.0", True),
        ("weight *= 2.0", True),
        ("weight = cutlass.Float32(2.0)", False),
    ],
    ids=["assignment", "augmented", "constant"],
)
def test_a_count_updated_in_the_loop_stays_the_tiles_extent(
    update: str, refused: bool
) -> None:
    src = _COUNT_UPDATED_IN_THE_LOOP.format(update=update)
    if refused:
        with pytest.raises(exc.BackendUnsupported, match=r"tile's extent \(weight\)"):
            _hoist(src)
    else:
        assert "_helion_vfold_acc" not in _hoist(src)


# A V-loop under a statement whose lists the hoist does not walk is neither
# hoisted nor checked by the walk: it is checked where it stands, refused
# where the check gives a reason and left as written where it does not.
_LOOPS_LEFT_IN_PLACE = {
    "per_element": (
        "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))",
        "    vals.append(v - s)",
    ),
    "carry": (
        "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))",
        "    acc = acc + s",
    ),
}


@pytest.mark.parametrize("loop", list(_LOOPS_LEFT_IN_PLACE))
@pytest.mark.parametrize("enclosing", list(_ENCLOSING))
def test_a_loop_the_walk_does_not_reach_is_checked(enclosing: str, loop: str) -> None:
    template, indent = _ENCLOSING[enclosing]
    lines = [
        "for vec_lane_1 in cutlass.range_constexpr(4):",
        "    v = cutlass.Float32(_v0[vec_lane_1])",
        *_LOOPS_LEFT_IN_PLACE[loop],
    ]
    src = template.format(loop=textwrap.indent("\n".join(lines), indent))
    if loop == "per_element":
        with pytest.raises(
            exc.BackendUnsupported, match="other than an assignment reads"
        ):
            _hoist(src)
        return
    code = _hoist(src)
    assert code == ast.unparse(ast.parse(src)), code


def test_a_partial_combined_with_the_tiles_extent_is_refused() -> None:
    """Inductor's looped Welford, its V-loop kept by an element store beside
    two reductions: each lane's sum, divided by the tile's count that the
    statements ahead of the loop compute from tile_end, is taken for the
    tile's mean and merged with the tile's weight once per lane."""
    src = """
    for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
        tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
        count = cutlass.Float32(1.0 * (tile_end + -1 * tile_offset_1 + 0.0))
        scale = 1.0 / (_BLOCK_SIZE_1 + 0.0)
        weight = count * scale
        share = count / (acc2 + count)
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
            scaled = v * scale
            s = cutlass.Float32(cute.arch.warp_reduction_sum(scaled, threads_in_group=32))
            mean_c = s / weight
            d = v - mean_c
            square = d * d
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
            acc = acc + (mean_c - acc) * share
            acc1 = acc1 + m2_c
        acc2 = acc2 + count
    """
    with pytest.raises(exc.BackendUnsupported, match="combined with the tile's extent"):
        _hoist(src)


def test_a_partial_combined_with_a_count_the_loop_computes_is_refused() -> None:
    """The same merge with the tile's count computed inside the V-loop from
    tile_end; a mask compared against tile_end (under a cast) is no count."""
    src = """
    for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
        tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
            inside = cutlass.Boolean(lane_base + vec_lane_1 < tile_end)
            kept = v if inside else cutlass.Float32(0)
            s = cutlass.Float32(cute.arch.warp_reduction_sum(kept, threads_in_group=32))
            count = cutlass.Float32(tile_end - tile_offset_1)
            mean_c = s / count
            d = v - mean_c
            square = d * d
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
            acc = acc + mean_c
            acc1 = acc1 + m2_c
    """
    with pytest.raises(exc.BackendUnsupported, match=r"tile's extent \(count\)"):
        _hoist(src)


def test_a_sum_of_partials_of_scaled_elements_stays() -> None:
    """Elements scaled by the tile's count ahead of their reduce: each lane's
    partial is a sum, and adding every lane's into the carry gives the
    tile's, so the loop stays (the partial is no extent of the tile)."""
    src = textwrap.dedent(
        """
        for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
            tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
            w = cutlass.Float32(1.0) / cutlass.Float32(tile_end - tile_offset_1)
            for vec_lane_1 in cutlass.range_constexpr(4):
                v = cutlass.Float32(_v0[vec_lane_1])
                (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
                t = v * w
                s = cutlass.Float32(cute.arch.warp_reduction_sum(t, threads_in_group=32))
                square = t * t
                q = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
                total = total + s
                total2 = total2 + q
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


@helion.kernel(backend="cute", static_shapes=True)
def _welford_with_copy(
    x: torch.Tensor, copy: torch.Tensor, out_mean: torch.Tensor, out_m2: torch.Tensor
) -> None:
    # Inductor's looped Welford of a BatchNorm over its NCHW rdim N * H * W
    # (4 x 96 of each of 8 channels), whose chunk loop also copies the values
    # it reads: x and copy are flat [4 * 8 * 96].
    for tile_x in hl.tile(8):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        acc1 = hl.zeros([tile_x], dtype=torch.float32)
        acc2 = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(384):
            index = (
                96 * tile_x.index.reshape([tile_x, 1])
                + 768 * (tile_r.index // 96)
                + tile_r.index % 96
            )
            v = x[index]
            copy[index] = v
            weight = 1.0 * (tile_r.end - tile_r.begin)
            scale = 1.0 / tile_r.block_size
            block_sum = torch.sum(v * scale, -1)
            full = hl.full([], weight, dtype=torch.float32)
            block_mean = block_sum / (full * scale)
            d = v - block_mean.reshape([tile_x, 1])
            block_m2 = torch.sum(d * d, -1)
            new_weight = acc2 + weight
            delta = torch.where(acc == block_mean, 0.0, block_mean - acc)
            share = torch.where(new_weight == 0.0, 0.0, full / new_weight)
            acc = acc + delta * share
            acc1 = acc1 + block_m2 + delta * (acc2 * share) * delta
            acc2 = new_weight
        out_mean[tile_x] = acc
        out_m2[tile_x] = acc1


def _welford_config(vector: int) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 512], num_threads=[1, 128], cute_vector_widths=[1, vector]
    )


@pytest.mark.parametrize("vector", [1, 4])
def test_a_welford_chunk_loop_that_stores_apart_folds_its_vector_lanes(
    vector: int,
) -> None:
    """The copy's tensor is apart from x (two allocations): the chunk's two
    reductions fold over the vector lanes, one block reduction each, and
    the copy's stores run in the first fold loop
    (KernelTensors.store_keeps_loads())."""
    x = torch.empty(4 * 8 * 96, dtype=torch.float32)
    args = (x, torch.empty_like(x), torch.empty(8), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_welford_with_copy, args)
        code = bound.to_code(
            bound.config_spec.normalized_config(_welford_config(vector))
        )
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == 2, code
    if vector > 1:
        assert "_helion_vfold_acc_1" in code, code


def test_a_welford_chunk_loop_that_may_store_into_its_input_is_refused() -> None:
    """The copy may write x itself (the same tensor passed twice): a second
    fold loop would read the stored values, so the loop keeps its lanes, and
    each lane's block sum would be read as the chunk's (on GB300 the mean of
    3136 values of x + 1 came out 0.2): the config is refused."""
    x = torch.empty(4 * 8 * 96, dtype=torch.float32)
    args = (x, x, torch.empty(8), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_welford_with_copy, args)
        config = bound.config_spec.normalized_config(_welford_config(4))
        with pytest.raises(exc.BackendUnsupported, match="the tile's extent"):
            bound.to_code(config)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_welford_chunk_loop_that_stores_apart_matches_eager() -> None:
    """The folded Welford beside the copy's stores: the copy, the mean and
    m2 of each channel of an NCHW [4, 8, 96] (one partial last chunk of
    the 384 values at a block of 256) match eager."""
    kernel = helion.kernel(
        _welford_with_copy.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
        ),
    )
    image = torch.randn(4, 8, 96, device=DEVICE) + 1.0
    x = image.reshape(-1)
    copy = torch.empty_like(x)
    mean = torch.empty(8, device=DEVICE)
    m2 = torch.empty(8, device=DEVICE)
    kernel(x, copy, mean, m2)
    torch.testing.assert_close(copy, x, rtol=0, atol=0)
    channels = image.permute(1, 0, 2).reshape(8, -1)
    torch.testing.assert_close(mean, channels.mean(-1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        m2,
        ((channels - channels.mean(-1, keepdim=True)) ** 2).sum(-1),
        rtol=1e-4,
        atol=1e-4,
    )
