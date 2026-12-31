"""The collapsed flex envelope on the GPU: a collapsed attention kernel whose
stage the attention matcher does not classify runs on the fused flash bodies
with its stage as the flex regions and a KV walk derived from its mask
(``helion._compiler.cute.collapsed_flex_match``).

Each case compares the fused kernel with the kernel's own statements over
whole rows (``helion._testing.cute_collapsed_flex.reference``): masks of the
coordinates and of gathered tables, a score transform with tables, queries
and keys of different lengths, grouped queries, a mask that reads the
batch-head index, table loads the host and the device hook have to read
alike, rows that see no key and rows whose scores all lie below the
sentinel the running max starts at.  The code generation checks are in
``test_cute_collapsed_flex.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import cute_collapsed_flex
from helion._testing import skipUnlessBackends
from helion._testing.cuda_graph import cuda_graph_for_replay
from helion._testing.cute_collapsed_flex import SENTINEL
from helion._testing.cute_collapsed_flex import collapsed_attention
from helion._testing.cute_collapsed_flex import collapsed_attention_natural
from helion._testing.cute_collapsed_flex import reference
from helion._testing.cute_collapsed_flex import stage_batch_window
from helion._testing.cute_collapsed_flex import stage_dilated_window
from helion._testing.cute_collapsed_flex import stage_document
from helion._testing.cute_collapsed_flex import stage_entries_above
from helion._testing.cute_collapsed_flex import stage_global_window
from helion._testing.cute_collapsed_flex import stage_hidden_rows
from helion._testing.cute_collapsed_flex import stage_key_interval
from helion._testing.cute_collapsed_flex import stage_log_sigmoid
from helion._testing.cute_collapsed_flex import stage_magnified_tanh
from helion._testing.cute_collapsed_flex import stage_narrow_index
from helion._testing.cute_collapsed_flex import stage_odd_entry_bias
from helion._testing.cute_collapsed_flex import stage_row_bounds
from helion._testing.cute_collapsed_flex import stage_rows_ahead
from helion._testing.cute_collapsed_flex import stage_scalar_table_window
from helion._testing.cute_collapsed_flex import stage_scaled_after_the_mask
from helion._testing.cute_collapsed_flex import stage_selected_bound
from helion._testing.cute_collapsed_flex import stage_sum_that_wraps
from helion._testing.cute_collapsed_flex import stage_sunk_rows
from helion._testing.cute_collapsed_flex import stage_table_bias
from helion._testing.cute_collapsed_flex import stage_wide_bound
from helion._testing.cute_collapsed_flex import stage_wrapped_flags
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytest.importorskip("cutlass")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    skipUnlessBackends(["cute"]),
]

_BLOCK_SIZES = [1, 128, 128]


@pytest.fixture(autouse=True)
def _require_fused_flash() -> None:
    """The fused bodies are tcgen05's: skip on a GPU without its 16-bit
    MMAs, where these kernels keep the generic lowering."""
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("the fused flash bodies need the tcgen05 fp16/bf16 MMA")


def _operands(
    shape: tuple[int, int, int, int, int],
    dtype: torch.dtype = torch.float16,
    *,
    kv_heads: int | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v)`` for ``(batch, heads, m, n, head_dim)``."""
    batch, heads, m_dim, n_dim, head_dim = shape
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    kv_heads = heads if kv_heads is None else kv_heads

    def randn(*size: int) -> torch.Tensor:
        return torch.randn(size, generator=generator, device=DEVICE).to(dtype)

    return (
        randn(batch, heads, m_dim, head_dim),
        randn(batch, kv_heads, n_dim, head_dim),
        randn(batch, kv_heads, n_dim, head_dim),
    )


def _unused() -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device=DEVICE)


def _run(
    stage: Callable[..., torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    **config: object,
) -> tuple[str, torch.Tensor]:
    """The generated code and the output of the fused kernel under the flash
    body's block sizes (and ``config``), from the sentinel start."""
    args = (q, k, v, t0, t1, stage, hl.constexpr(SENTINEL), hl.constexpr(1.0))
    return code_and_output(
        collapsed_attention, args, block_sizes=_BLOCK_SIZES, **config
    )


def _assert_fused(code: str) -> None:
    assert "'kind': 'helion_flash'" in code


def _assert_close(out: torch.Tensor, ref: torch.Tensor, atol: float = 2e-2) -> None:
    assert not torch.isnan(out).any()
    assert (out.float() - ref).abs().max().item() < atol


def test_mask_of_the_coordinates() -> None:
    """Index arithmetic alone (``abs``, ``%``): the derived walk skips the
    tiles past the window and runs the mask hook on the rest."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    code, out = _run(stage_dilated_window, q, k, v, _unused(), _unused())
    _assert_fused(code)
    assert "flex_derived_tables" in code
    _assert_close(out, reference(stage_dilated_window, q, k, v, (None, None)))


def test_mask_of_a_gathered_table_follows_the_table() -> None:
    """A 1-D id table gathered by row and by column.  The derived walk is
    cached behind the table: an in-place change of the ids, and another
    table, give the masks of the new ids."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    ids = torch.repeat_interleave(
        torch.arange(4, dtype=torch.int32, device=DEVICE), 128
    )
    code, out = _run(stage_document, q, k, v, ids, _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_document, q, k, v, (ids, None)))
    # In place: two documents of 256 tokens.
    ids.copy_(
        torch.repeat_interleave(torch.arange(2, dtype=torch.int32, device=DEVICE), 256)
    )
    _, out = _run(stage_document, q, k, v, ids, _unused())
    _assert_close(out, reference(stage_document, q, k, v, (ids, None)))
    # Another tensor: documents that end inside a tile.
    ragged = torch.repeat_interleave(
        torch.arange(8, dtype=torch.int32, device=DEVICE),
        torch.tensor([40, 88, 100, 28, 60, 68, 90, 38], device=DEVICE),
    )
    _, out = _run(stage_document, q, k, v, ragged, _unused())
    _assert_close(out, reference(stage_document, q, k, v, (ragged, None)))


@helion.kernel(backend="cute", config=helion.Config(block_sizes=[128]))
def _store_ids(source: torch.Tensor, target: torch.Tensor) -> None:
    """A store through the raw pointer: a Helion kernel's write does not
    move its target's version counter."""
    for tile in hl.tile(source.size(0)):
        target[tile] = source[tile]


def _documents(*lengths: int) -> torch.Tensor:
    """Document ids for documents of the given lengths."""
    return torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device=DEVICE),
        torch.tensor(lengths, device=DEVICE),
    )


# Each case renders another reader of the walk's tables: the pair items'
# bitmask words alone, the persistent walk's item order and host flags
# beside them, and the register bitmasks the device builds from the four
# tables themselves.
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"cute_flash_persistent": True},
        {"cute_flash_flex_item_words": False},
    ],
    ids=["item-words", "persistent-item-order", "register-bitmasks"],
)
def test_a_write_that_skips_the_version_counter_is_seen(config: dict) -> None:
    """The derived walk is cached behind the version counter of the table
    its mask reads, which a store by a Helion kernel and a CUDA-graph
    replay of the table's producer leave where it was.  The launch that
    follows such a write still computes the mask of the table as it is:
    keys the cached lists skipped are attended, keys they took whole are
    masked (the kernel compares the table with the contents its lists were
    derived from, on the device, and walks every tile when they differ).  A
    write through torch has the lists derived again."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    ids = _documents(128, 128, 128, 128)

    def check() -> torch.Tensor:
        code, out = _run(stage_document, q, k, v, ids, _unused(), **config)
        _assert_fused(code)
        assert ("flex_guarded_table" in code) == (
            config.get("cute_flash_flex_item_words") is False
        )
        _assert_close(out, reference(stage_document, q, k, v, (ids, None)))
        return out

    def differ(a: torch.Tensor, b: torch.Tensor) -> bool:
        return (a.float() - b.float()).abs().max().item() > 0.05

    four = check()
    version = ids._version
    # A Helion kernel stores two documents of 256 tokens: tiles the cached
    # lists skip are visible now.
    _store_ids(_documents(256, 256), ids)
    assert ids._version == version
    two = check()
    assert differ(two, four)
    # And documents that end inside tiles the cached lists took whole.
    _store_ids(_documents(40, 88, 100, 28, 60, 68, 90, 38), ids)
    assert ids._version == version
    ragged = check()
    assert differ(ragged, two) and differ(ragged, four)
    # A producer in a CUDA graph: recording the copy moves the counter (the
    # lists are derived again, from the ids the table still holds), a
    # replay writes the table and leaves the counter alone.
    source = _documents(128, 128, 128, 128)
    with cuda_graph_for_replay() as graph:
        with torch.cuda.graph(graph):
            ids.copy_(source)
        assert not differ(check(), ragged)
        version = ids._version
        graph.replay()
        torch.cuda.synchronize()
        assert ids._version == version
        assert not differ(check(), four)
        source.copy_(_documents(256, 256))
        graph.replay()
        torch.cuda.synchronize()
        assert ids._version == version
        assert not differ(check(), two)
    # Through torch: the lists are derived again, with the same result.
    torch.autograd.graph.increment_version(ids)
    assert not differ(check(), two)


def test_cuda_graph_replay_derives_the_walk_from_the_table_it_reads() -> None:
    """A captured launch rebuilds the derived tables inside the graph (a
    predicate that reads a tensor is never served from the cache there), so
    a replay follows the ids the table holds when it runs."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    ids = torch.repeat_interleave(
        torch.arange(4, dtype=torch.int32, device=DEVICE), 128
    )
    args = (
        *(q, k, v, ids, _unused(), stage_document),
        *(hl.constexpr(SENTINEL), hl.constexpr(1.0)),
    )
    bound = collapsed_attention.bind(args)
    bound.set_config(helion.Config(block_sizes=_BLOCK_SIZES))
    eager = bound(*args)
    with cuda_graph_for_replay() as graph:
        with torch.cuda.graph(graph):
            out = bound(*args)
        out.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
        # Two documents of 256 tokens: tiles the first capture skipped.
        ids.copy_(
            torch.repeat_interleave(
                torch.arange(2, dtype=torch.int32, device=DEVICE), 256
            )
        )
        out.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        _assert_close(out, reference(stage_document, q, k, v, (ids, None)))
        assert not torch.equal(out, eager)


def test_cuda_graph_capture_keeps_the_tables_of_its_host_scalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A captured launch whose mask reads a host scalar derives its tables
    inside the graph too: served from the cache, they would be freed by the
    next launch with another value, and the replay would walk whatever the
    allocator put there since."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    args = (
        *(q, k, v, _unused(), _unused(), stage_global_window),
        *(hl.constexpr(SENTINEL), hl.constexpr(1.0)),
    )
    bound = collapsed_attention.bind(args)
    bound.set_config(helion.Config(block_sizes=_BLOCK_SIZES))
    narrow = reference(stage_global_window, q, k, v, (None, None))
    _assert_close(bound(*args), narrow)
    with cuda_graph_for_replay() as graph:
        with torch.cuda.graph(graph):
            out = bound(*args)
        monkeypatch.setattr(cute_collapsed_flex, "GLOBAL_WINDOW", 300)
        wide = bound(*args)
        _assert_close(wide, reference(stage_global_window, q, k, v, (None, None)))
        # Tensors of the tables' sizes, to land on memory the launch freed.
        filler = [
            torch.full(shape, 3, dtype=torch.int32, device=DEVICE)
            for shape in ((1, 1, 4, 4), (1, 1, 4))
            for _ in range(64)
        ]
        out.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        _assert_close(out, narrow)
        assert not torch.equal(out, wide)
        del filler


@pytest.mark.parametrize(
    ("stage", "make_tables"),
    [
        pytest.param(
            stage_scalar_table_window,
            lambda: (torch.tensor(40, dtype=torch.int32, device=DEVICE), _unused()),
            id="rank-0-table",
        ),
        pytest.param(
            stage_narrow_index,
            lambda: (
                torch.repeat_interleave(
                    torch.arange(4, dtype=torch.int32, device=DEVICE), 64
                ),
                _unused(),
            ),
            id="int16-index",
        ),
        pytest.param(
            stage_selected_bound,
            lambda: (
                torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=DEVICE),
                torch.stack([torch.zeros(256), torch.arange(256)])
                .to(torch.int32)
                .to(DEVICE),
            ),
            id="index-loaded-from-a-table",
        ),
    ],
)
def test_table_loads_the_host_reads_like_the_hook(
    stage: Callable[..., torch.Tensor],
    make_tables: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """A table without an index, an index narrower than torch gathers with,
    and an index loaded from another table (which the host cannot evaluate:
    every tile runs the hook)."""
    q, k, v = _operands((1, 2, 256, 256, 64))
    t0, t1 = make_tables()
    code, out = _run(stage, q, k, v, t0, t1)
    _assert_fused(code)
    _assert_close(out, reference(stage, q, k, v, (t0, t1)))


def test_gather_past_its_table_reads_zero_on_every_tile() -> None:
    """The last 64 rows index a boolean table past its end.  The hook reads
    0 there (hidden rows) and so does the host that derives the walk: with
    the nearest entry instead, the second query tile would be found full
    and its last rows would attend every key."""
    q, k, v = _operands((1, 2, 256, 256, 64))
    marks = torch.ones(256, dtype=torch.bool, device=DEVICE)
    marks[40:60] = False
    code, out = _run(stage_rows_ahead, q, k, v, marks, _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_rows_ahead, q, k, v, (marks, None)))
    assert (out[:, :, 192:] == 0).all()
    assert (out[:, :, 128:192] != 0).any()


def test_index_conversion_that_wraps_reads_the_wrapped_entry() -> None:
    """``kv_idx.to(torch.uint8)`` maps key 256 to 0.  512 keys over a table
    whose first 256 flags alternate and whose last 256 are clear: every
    second key is visible, where a run of the table at ``kv_idx`` would
    hide the second half."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    flags = torch.zeros(512, dtype=torch.bool, device=DEVICE)
    flags[0:256:2] = True
    code, out = _run(stage_wrapped_flags, q, k, v, flags, _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_wrapped_flags, q, k, v, (flags, None)))


def test_comparison_with_an_int64_bound_past_int32() -> None:
    """Rows alternate between a key bound of 0 (no key: a 0 row) and of
    ``2**32 + 64`` (every key), so every tile is partial and the hook
    compares in int64: as an int32 the large bound would be 64."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    bounds = torch.zeros(256, dtype=torch.int64, device=DEVICE)
    bounds[1::2] = 2**32 + 64
    code, out = _run(stage_wide_bound, q, k, v, bounds, _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_wide_bound, q, k, v, (bounds, None)))
    assert (out[:, :, 0::2] == 0).all()


def test_row_bounds_at_the_int32_limits() -> None:
    """``INT32_MIN`` / ``INT32_MAX`` as "no bound" in per-row key bounds:
    the hook's keep words compare a key with them without wrapping (the
    lane limit ``bound - chunk base``, plus one for ``<=``, leaves int32)."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    rows = torch.arange(256, device=DEVICE)
    limits = torch.iinfo(torch.int32)
    kind = rows % 4
    # No lower bound, no upper bound, neither, and no key at all.
    begin = torch.where(kind == 0, limits.min, rows - 100)
    begin = torch.where(kind == 2, limits.min, begin)
    begin = torch.where(kind == 3, limits.max, begin).to(torch.int32)
    end = torch.where(kind == 1, limits.max, rows + 150)
    end = torch.where(kind == 2, limits.max, end)
    end = torch.where(kind == 3, limits.min, end).to(torch.int32)
    for form in ("bitmask", "element"):
        code, out = _run(
            stage_row_bounds, q, k, v, begin, end, cute_flash_flex_mask_form=form
        )
        _assert_fused(code)
        assert ("_cute_flex_lane_limit" in code) == (form == "bitmask")
        _assert_close(out, reference(stage_row_bounds, q, k, v, (begin, end)))
        assert (out[:, :, 3::4] == 0).all() and (out[:, :, 2::4] != 0).any()


def _stage_every_key(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    return torch.where(kv_idx >= 0, qk, float("-inf"))


def test_an_int32_sum_that_wraps_is_the_kernels() -> None:
    """``kv_idx + (2**31 - 128)`` wraps from key 128 on in the kernel, in
    the host's predicate and in the hook: odd rows attend the first 128
    keys alone (with the constant cancelled they would attend all)."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    code, out = _run(stage_sum_that_wraps, q, k, v, _unused(), _unused())
    _assert_fused(code)
    ref = reference(stage_sum_that_wraps, q, k, v, (None, None))
    _assert_close(out, ref)
    dense = reference(_stage_every_key, q, k, v, (None, None))
    assert (ref[:, :, 1::2] - dense[:, :, 1::2]).abs().max() > 0.05
    assert (ref[:, :, 0::2] - dense[:, :, 0::2]).abs().max() == 0


def test_scores_of_billions_are_centred_like_the_kernel() -> None:
    """Equal scores of about ``-4.6e9`` (fp16 ``q = 16384``, ``k =
    -24576``): the kernel subtracts the row max from the scaled scores, so
    every probability is 1 and the output is the mean of the visible
    values, 1.  The fused body subtracts the row max before it scales
    (``centre_first``); folding the scaled max into the exp2 pass's FMA
    leaves the row at the rounding error of ``max * scale``, 256 base-2
    exponents here, and stores NaN."""
    q, k, v = _operands((1, 2, 256, 256, 64))
    q = torch.full_like(q, 16384.0)
    k = torch.full_like(k, -24576.0)
    v = torch.ones_like(v)
    for config in ({}, {"cute_flash_pipeline_family": "ws_2cta"}):
        code, out = _run(stage_dilated_window, q, k, v, _unused(), _unused(), **config)
        _assert_fused(code)
        assert "centre_first=True" in code
        assert (out == 1).all()
    # Odd keys 2**-9 further down, with a value of 3.  A row sees the keys
    # of its own parity: the odd rows' scores are all the smaller ones (an
    # output of 3), the even rows' all the larger ones (1).
    k[:, :, 1::2] = -24576.0 * (1 + 2.0**-9)
    v[:, :, 1::2] = 3.0
    _, out = _run(stage_dilated_window, q, k, v, _unused(), _unused())
    _assert_close(out, reference(stage_dilated_window, q, k, v, (None, None)))
    assert (out[:, :, 0::2] == 1).all() and (out[:, :, 1::2] == 3).all()


def test_predicate_that_compares_floats_runs_the_hook_on_every_tile() -> None:
    """A mask that loads and compares an fp32 table: the host evaluates
    predicates of integers and booleans alone, so every tile is partial and
    the hook decides each element."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    table = torch.rand(512, device=DEVICE)
    code, out = _run(stage_entries_above, q, k, v, table, _unused())
    _assert_fused(code)
    assert "key='all-partial'" in code
    _assert_close(out, reference(stage_entries_above, q, k, v, (table, None)))


def test_score_transform_that_magnifies_tanh_near_zero() -> None:
    """``qk + 2**32 * tanh(x)`` with zero logits, half the keys at ``x =
    0`` and half at ``2**-30`` (a bias of 4), V marking the second half:
    16 / 17.  The hook's exp2 identity for ``tanh`` gives 0 at ``2**-30``
    and an output of 1 / 2; a collapsed stage computes the backend's
    ``tanh``."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    q, k = torch.zeros_like(q), torch.zeros_like(k)
    table = torch.zeros(512, device=DEVICE)
    table[256:] = 2.0**-30
    v = torch.zeros_like(v)
    v[:, :, 256:] = 1.0
    code, out = _run(stage_magnified_tanh, q, k, v, table, _unused())
    _assert_fused(code)
    assert "_cute_flex_tanh" not in code
    _assert_close(out, reference(stage_magnified_tanh, q, k, v, (table, None)))
    assert (out.float() - 16 / 17).abs().max() < 2e-2


def test_score_transform_with_an_fp64_remainder() -> None:
    """A bias on the keys whose fp64 table entry is odd: the hook computes
    the remainder in fp64 (``2**24 + 1`` is odd; narrowed to fp32 it is
    ``2**24``, and no key would be biased)."""
    q, k, v = _operands((1, 2, 256, 512, 64))
    table = torch.full((512,), 2.0**24, dtype=torch.float64, device=DEVICE)
    table[::2] += 1.0
    code, out = _run(stage_odd_entry_bias, q, k, v, table, _unused())
    _assert_fused(code)
    ref = reference(stage_odd_entry_bias, q, k, v, (table, None))
    _assert_close(out, ref)
    unbiased = reference(stage_odd_entry_bias, q, k, v, (torch.zeros_like(table), None))
    assert (ref - unbiased).abs().max() > 0.05


def test_queries_and_keys_of_different_lengths() -> None:
    """384 query rows over 256 keys with two per-key bound tables; rows
    past the last interval see no key and store 0."""
    q, k, v = _operands((1, 2, 384, 256, 64))
    key = torch.arange(256, device=DEVICE)
    start = (key // 64 * 64).to(torch.int32)
    end = start + 160
    code, out = _run(stage_key_interval, q, k, v, start, end)
    _assert_fused(code)
    ref = reference(stage_key_interval, q, k, v, (start, end))
    _assert_close(out, ref)
    assert (out[:, :, 352:] == 0).all()


def test_score_transform_with_tables_under_a_mask() -> None:
    """A gathered relative bias times a per-head scale (the score region,
    which reads the kernel's scaled scores) under the causal mask."""
    q, k, v = _operands((2, 4, 256, 256, 64))
    bias = torch.randn(1023, device=DEVICE)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0], device=DEVICE)
    code, out = _run(stage_table_bias, q, k, v, bias, scale)
    _assert_fused(code)
    _assert_close(out, reference(stage_table_bias, q, k, v, (bias, scale)))


def test_trailing_factor_of_its_own_under_a_mask() -> None:
    """``where(pred, qk, -inf) * 1.5``: the factor is not the softmax's, so
    the whole stage is the score region (its ``-inf`` included) and every
    tile is walked."""
    q, k, v = _operands((1, 2, 256, 256, 64))
    code, out = _run(stage_scaled_after_the_mask, q, k, v, _unused(), _unused())
    _assert_fused(code)
    assert "flex_derived_tables" not in code
    ref = reference(stage_scaled_after_the_mask, q, k, v, (None, None))
    _assert_close(out, ref)


def test_score_transform_without_a_mask_in_natural_units() -> None:
    """``log(sigmoid(s) + 1)`` on bf16 operands of head dim 128: no mask, so
    the walk is the dense one and no table is derived."""
    q, k, v = _operands((1, 2, 256, 256, 128), torch.bfloat16)
    code, out = code_and_output(
        collapsed_attention_natural,
        (q, k, v, stage_log_sigmoid),
        block_sizes=_BLOCK_SIZES,
    )
    _assert_fused(code)
    assert "flex_derived_tables" not in code
    _assert_close(out, reference(stage_log_sigmoid, q, k, v, natural=True), 3e-2)


def test_grouped_queries() -> None:
    """Four query heads over two K/V heads: K/V are read at ``b // 2``."""
    q, k, v = _operands((1, 4, 256, 256, 64), kv_heads=2)
    code, out = _run(stage_dilated_window, q, k, v, _unused(), _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_dilated_window, q, k, v, (None, None)))


def test_mask_that_reads_the_batch_head_index() -> None:
    """A per-head window: the derived tables hold one row set per batch
    head, and the regions' ``b`` is the collapsed batch-head index."""
    q, k, v = _operands((2, 2, 256, 256, 64))
    windows = torch.tensor([8, 64, 200, 0], dtype=torch.int32, device=DEVICE)
    code, out = _run(stage_batch_window, q, k, v, windows, _unused())
    _assert_fused(code)
    assert "batch=4)" in code
    _assert_close(out, reference(stage_batch_window, q, k, v, (windows, None)))


def test_mask_host_scalar_follows_its_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """A module global the mask reads is a runtime scalar of the hook and
    of the derived tables: changing it between launches changes the mask."""
    q, k, v = _operands((1, 2, 512, 512, 64))
    code, out = _run(stage_global_window, q, k, v, _unused(), _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage_global_window, q, k, v, (None, None)))
    monkeypatch.setattr(cute_collapsed_flex, "GLOBAL_WINDOW", 300)
    _, wide = _run(stage_global_window, q, k, v, _unused(), _unused())
    _assert_close(wide, reference(stage_global_window, q, k, v, (None, None)))
    assert not torch.equal(wide, out)


def test_rows_without_a_key_and_rows_below_the_sentinel() -> None:
    """The running max starts at the ``-1e30`` sentinel.  A row that sees no
    key stores 0.  So does a row whose scores all lie below the sentinel
    (equal fp16 operands beside a bias of ``-1e35``): the kernel keeps its
    start there, where a body that started from ``-inf`` would store the
    softmax of the equal scores, 1."""
    shape = (1, 2, 256, 256, 64)
    q, k, v = _operands(shape)
    hidden = torch.ones(256, dtype=torch.bool, device=DEVICE)
    hidden[128:160] = False
    code, out = _run(stage_hidden_rows, q, k, v, hidden, _unused())
    _assert_fused(code)
    assert "sentinel_row_sum" in code
    _assert_close(out, reference(stage_hidden_rows, q, k, v, (hidden, None)))
    assert (out[:, :, 128:160] == 0).all()
    assert (out[:, :, :128] != 0).any()

    q = torch.ones_like(q)
    k = -torch.ones_like(k)
    v = torch.ones_like(v)
    visible = torch.ones(256, dtype=torch.bool, device=DEVICE)
    sunk = torch.full((256,), -1e35, device=DEVICE)
    code, out = _run(stage_sunk_rows, q, k, v, visible, sunk)
    _assert_fused(code)
    ref = reference(stage_sunk_rows, q, k, v, (visible, sunk))
    assert (ref == 0).all()
    assert (out == 0).all()
    # The same transform on scores above the sentinel: the softmax of equal
    # scores.
    level = torch.zeros(256, device=DEVICE)
    _, out = _run(stage_sunk_rows, q, k, v, visible, level)
    _assert_close(out, reference(stage_sunk_rows, q, k, v, (visible, level)))
    assert (out == 1).all()


def _stage_floor_divided_steps(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Whole numbers 0.0 to 6.0 floor-divided by 0.1 as a score bias:
    eager's kernel gives 0, 9, 19, 29, 39, 49, 59 where ``floor(x / 0.1)``
    gives 0, 10, 20, 30, 40, 50, 60."""
    steps = ((q_idx - kv_idx) % 7).to(torch.float32) // 0.1
    return torch.where(q_idx >= kv_idx, qk + steps * 0.25, float("-inf"))


def _stage_negative_power(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    return torch.where(q_idx >= kv_idx, (torch.abs(qk) + 0.5) ** -2, float("-inf"))


def _stage_float_as_byte(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A float entry converted to uint8: eager converts it through int64
    and keeps the low byte (-1.0 is 255, 300.0 is 44, 65536.0 is 0)."""
    return torch.where(hl.load(t0, [kv_idx]).to(torch.uint8) > 100, qk, float("-inf"))


def _stage_int8_as_uint32(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A signed byte converted to uint32: eager wraps it (-5 is 4294967291).
    Eager compares no uint32, so the stage widens the value first."""
    entry = hl.load(t0, [kv_idx]).to(torch.uint32).to(torch.int64)
    return torch.where(entry > 1000, qk, float("-inf"))


@pytest.mark.parametrize(
    "stage",
    [
        _stage_floor_divided_steps,
        _stage_negative_power,
        _stage_float_as_byte,
        _stage_int8_as_uint32,
    ],
    ids=["floor-division", "negative-power", "float-to-uint8", "int8-to-uint32"],
)
def test_the_hook_computes_a_stage_op_as_eager_does(
    stage: Callable[..., torch.Tensor],
) -> None:
    """Stage ops whose lowering is Helion's own (a float ``//``, a negative
    power) and conversions that eager wraps: on the same operand the device
    hook of the fused bodies computes the op as the kernel's statement does
    in eager. A ``floor(x / 0.1)`` in the hook would move the scores of the
    first case by 0.25 a step.

    The operands here are whole numbers, a table's entries and a smooth
    function of the scores. A jump of the scores themselves is not
    captured: the fused bodies scale the fp32 product where the kernel
    rounds ``q * scale`` first (``collapsed_flex_match``), so
    ``(qk // 0.1) * 0.125`` would take the other side of a step for the
    scores within that rounding of one (GB300, these operands, when such a
    stage was fused: 2 of 512 rows differed, by up to 0.063; the generic
    lowering by 0.001)."""
    q, k, v = _operands((1, 2, 256, 256, 64))
    table = _unused()
    if stage is _stage_float_as_byte:
        table = torch.tensor(
            [-1.0, 50.0, 300.0, 65536.0, 200.0, -200.0, 100.5, 101.0], device=DEVICE
        ).repeat(32)
    if stage is _stage_int8_as_uint32:
        table = torch.tensor(
            [-5, 5, -128, 127, 0, -1, 100, 3], dtype=torch.int8, device=DEVICE
        ).repeat(32)
    code, out = _run(stage, q, k, v, table, _unused())
    _assert_fused(code)
    _assert_close(out, reference(stage, q, k, v, (table, None)))
