"""Check signed scale folding against independent blocked tensors, including K padding."""

from __future__ import annotations

import inspect
import re
from types import FunctionType
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cutlass")

from helion._compiler.cute import block_scaled_runtime as runtime

pytestmark = pytest.mark.cpu_only


def _host_transform(fn, **bindings) -> FunctionType:
    body = inspect.unwrap(fn)
    # CuTe replaces __code__ on first compile, retaining the original Python
    # body for preprocessing. Host arithmetic must always run that body.
    code = getattr(body, "_original_code", body.__code__)
    return FunctionType(code, {**body.__globals__, **bindings})


@pytest.mark.parametrize("bk", [64, 128, 256])
def test_wide_direct_scale_stage_matches_blocked_tensor(bk: int) -> None:
    # Run the actual scalar CuTe transform functions over host integers. The
    # oracle lays out a [row, group] scale tensor with reshape/transpose; it
    # does not reproduce the inverse word-coordinate formula under test.
    scalar = SimpleNamespace(
        Uint32=int, Uint64=int, const_expr=lambda value: value, range_constexpr=range
    )
    mask = _host_transform(runtime._mask_tail_scale_pair, cutlass=scalar)
    load = _host_transform(
        runtime._direct_scale_load, cutlass=scalar, _mask_tail_scale_pair=mask
    )
    fold = _host_transform(runtime._direct_scale_fold, cutlass=scalar)
    rows, groups = 256, bk // 16
    rng = np.random.default_rng(404)
    logical = rng.integers(0, 256, (rows, groups), dtype=np.uint8)
    logical[:, -2:] = 255  # NaNs in unused K groups of *both* row chunks
    logical[128, 0] = 128  # negative zero on the first scale of the second chunk

    def block(x):
        return x.reshape(2, 4, 32, -1, 4).transpose(0, 3, 2, 1, 4).copy().ravel()

    pairs = block(logical).view(np.uint64).tolist()
    word_count = 2 * len(pairs)
    row_bytes = bk // 2
    chunk_mask = row_bytes // 16 - 1
    physical_count = rows * row_bytes // 8
    data = rng.integers(0, 1 << 64, physical_count, dtype=np.uint64)
    indices = np.arange(physical_count, dtype=np.uint64).reshape(rows, groups) * 8
    address = ((indices ^ (((indices >> 7) & chunk_mask) << 4)) // 8).astype(int)
    assert np.unique(address).size == physical_count
    sentinel = 0xDAB0DAB0
    for ki in (0, 1):
        # Check stage 1 and its guards; stage 0 must remain unmodified.
        sf = [sentinel] * len(pairs) + pairs.copy() + [sentinel]
        payload = [sentinel] * physical_count + data.tolist() + [sentinel]
        for ix in range(len(pairs)):
            x, y = load(ix, False, 1, sf, word_count, 128 * (bk // 64), (ki, 1, 2))
            fold(
                x,
                y,
                ix,
                1,
                sf,
                word_count,
                payload,
                physical_count * 8,
                row_bytes,
                chunk_mask,
                0,
                rows,
            )
        valid = logical.copy()
        if ki == 1:
            valid[:, -2:] = 0
        flips = (valid >> 7).astype(np.uint64) * np.uint64(0x8888888888888888)
        expected = data.copy()
        expected[address] ^= flips
        assert sf == [sentinel] * len(pairs) + block(valid & 127).view(
            np.uint64
        ).tolist() + [sentinel]
        assert payload == [sentinel] * physical_count + expected.tolist() + [sentinel]


def test_two_cta_direct_fold_preserves_both_scale_replicas_and_local_b() -> None:
    stub = SimpleNamespace(Uint64=int, const_expr=bool, range_constexpr=range)
    fold = _host_transform(runtime._direct_scale_fold, cutlass=stub)
    rng = np.random.default_rng(843)
    groups = 16
    signed = rng.integers(0, 256, (128, groups), dtype=np.uint8)
    signed[[0, 63, 64, 127], :4] = [0, 128, 127, 255]

    def blocked(x):
        return (
            x.reshape(4, 32, -1, 4).transpose(2, 1, 0, 3).copy().ravel().view(np.uint64)
        )

    page = blocked(signed)
    for rank in (0, 1):
        payload = rng.integers(0, 1 << 64, (64, groups), dtype=np.uint64)
        physical = np.arange(payload.size, dtype=np.uint64).reshape(payload.shape) * 8
        swizzled = ((physical ^ (((physical >> 7) & 7) << 4)) // 8).astype(int)
        source = np.empty_like(payload).ravel()
        source[swizzled] = payload
        sentinel = 0xDEAD1234
        sf = [sentinel] * page.size + page.tolist() + [sentinel]
        q = [sentinel] * source.size + source.tolist() + [sentinel]
        for i, pair in enumerate(page.tolist()):
            fold(
                pair,
                pair,
                i,
                1,
                sf,
                page.size * 2,
                q,
                source.nbytes,
                groups * 8,
                7,
                rank * 64,
                64,
            )
        assert sf == [sentinel] * page.size + blocked(signed & 127).tolist() + [
            sentinel
        ]
        local = signed[rank * 64 : (rank + 1) * 64]
        expected = np.empty_like(source)
        expected[swizzled] = payload ^ (
            (local >> 7).astype(np.uint64) * np.uint64(0x8888888888888888)
        )
        assert q == [sentinel] * source.size + expected.tolist() + [sentinel]


@pytest.mark.parametrize("ki", [0, 1], ids=["full-step", "padded-last-step"])
@pytest.mark.parametrize("rank", [0, 1], ids=["leader", "peer"])
def test_direct_stage_folds_only_in_the_warps_that_hold_a_change(
    rank: int, ki: int
) -> None:
    """``_fold_direct_stage`` of every transform thread of one CTA of a
    256-column pair, over host integers: scales as a quantizer writes them
    but for a few signs and, in a last K step, NaNs in the padding groups.
    A thread reports a change exactly for the pairs the blocked tensors
    change, a warp folds when one of its lanes does, the stage ends as the
    blocked oracle folds it, and each warp arrives once for its 32 lanes."""
    scalar = SimpleNamespace(
        Int32=int, Uint64=int, const_expr=lambda value: value, range_constexpr=range
    )
    mask = _host_transform(runtime._mask_tail_scale_pair, cutlass=scalar)
    load = _host_transform(
        runtime._direct_scale_load, cutlass=scalar, _mask_tail_scale_pair=mask
    )
    fold = _host_transform(runtime._direct_scale_fold, cutlass=scalar)
    threads, bk, groups = 256, 256, 16
    warps = [range(first, first + 32) for first in range(0, threads, 32)]
    rng = np.random.default_rng(1171)
    stored_a = rng.integers(0, 128, (128, groups), dtype=np.uint8)
    stored_b = rng.integers(0, 128, (256, groups), dtype=np.uint8)
    stored_a[[5, 77], [3, 9]] |= 128
    stored_b[[70, 200], [1, 6]] |= 128
    valid_a, valid_b = stored_a.copy(), stored_b.copy()
    if ki == 1:
        stored_a[:, -2:] = stored_b[:, -2:] = 255
        valid_a[:, -2:] = valid_b[:, -2:] = 0
    # Both CTAs hold every scale of B, and their own 128 columns of it.
    local_b = valid_b[rank * 128 : (rank + 1) * 128]
    data_a = rng.integers(0, 1 << 64, (128, groups), dtype=np.uint64)
    data_b = rng.integers(0, 1 << 64, (128, groups), dtype=np.uint64)
    physical = np.arange(128 * groups, dtype=np.uint64).reshape(128, groups) * 8
    address = ((physical ^ (((physical >> 7) & (bk // 32 - 1)) << 4)) // 8).astype(int)
    sentinel = 0xDAB0DAB0

    def blocked(x):
        # [128-row chunk][K quad][row % 32][row // 32][group % 4]
        return (
            x.reshape(-1, 4, 32, groups // 4, 4)
            .transpose(0, 3, 2, 1, 4)
            .copy()
            .ravel()
            .view(np.uint64)
        )

    def staged(values):
        # Stage 1 of two, with a guard behind it: the fold must leave both.
        return [sentinel] * len(values) + values.tolist() + [sentinel]

    def placed(data, signs):
        flips = (signs >> 7).astype(np.uint64) * np.uint64(0x8888888888888888)
        source = np.empty(data.size, dtype=np.uint64)
        source[address] = data ^ flips
        return source

    def side(half, stored, data):
        return runtime._TransformSide(
            transpose=False,
            rows=128,
            bk=bk,
            half=half,
            sf_words=None,
            sf_pairs=staged(blocked(stored)),
            sf_stage_words=stored.size // 4,
            words64=staged(placed(data, np.zeros_like(data, dtype=np.uint8))),
            words32=None,
            stage_bytes=8 * data.size,
            raw_base=0,
            raw_stage_bytes=0,
        )

    sides = (side(0, stored_a, data_a), side(rank * 128, stored_b, data_b))
    before = [blocked(stored_a), blocked(stored_b)]
    after = [blocked(valid_a & 127), blocked(valid_b & 127)]
    events: list[str] = []
    arrivals: list[tuple[object, object, int]] = []
    cluster_arrivals: list[tuple[object, object, int]] = []
    folds: list[tuple[int, int, tuple, bool]] = []

    def arrive(barrier, peer, count):
        events.append("arrive")
        arrivals.append((barrier, peer, count))

    def arrive_cluster(barrier, peer, count):
        events.append("arrive_cluster")
        cluster_arrivals.append((barrier, peer, count))

    def record(changed, stage, pairs, cluster):
        events.append("fold")
        folds.append((changed, stage, pairs, cluster))

    stage_fn = _host_transform(
        runtime._fold_direct_stage,
        cutlass=scalar,
        _spin_wait=lambda address, phase: events.append("spin"),
        _direct_scale_load=load,
        _fold_changed_pairs=record,
        _commit_direct_stage=_host_transform(
            runtime._commit_direct_stage,
            cutlass=scalar,
            cute=SimpleNamespace(arch=SimpleNamespace(mbarrier_arrive=arrive)),
            fence_release_shared_cluster=lambda: events.append("fence_cluster"),
            mbar_arrive_relaxed_cluster=arrive_cluster,
        ),
    )
    raw_pipe = SimpleNamespace(
        sync_object_full=SimpleNamespace(
            get_barrier=lambda index: SimpleNamespace(toint=lambda: 0)
        ),
        consumer_wait=lambda state: events.append("wait"),
        consumer_release=lambda state: events.append("release"),
    )
    ab_pipe = SimpleNamespace(
        sync_object_full=SimpleNamespace(get_barrier=lambda index: ("stage", index)),
        producer_mask="leader",
    )
    for ttid in range(threads):
        events.clear()
        states = [
            SimpleNamespace(index=1, phase=0, advance=lambda: events.append("advance"))
            for _ in range(2)
        ]
        stage_fn(ttid, threads, raw_pipe, ab_pipe, *states, sides, (ki, 1, 2))
        assert events == [
            "spin",
            "wait",
            "fold",
            *(["fence_cluster", "arrive_cluster"] if ttid % 32 == 0 else []),
            "release",
            "advance",
            "advance",
        ]
    assert arrivals == []
    assert cluster_arrivals == [(("stage", 1), "leader", 32)] * len(warps)
    assert all(cluster for _, _, _, cluster in folds)

    # One-CTA stages (``producer_mask is None``) keep the CTA-scoped arrival.
    one_cta_pipe = SimpleNamespace(
        sync_object_full=SimpleNamespace(get_barrier=lambda index: ("stage", index)),
        producer_mask=None,
    )
    one_cta_events: list[str] = []
    one_cta_arrivals: list[tuple[object, object, int]] = []
    commit_one_cta = _host_transform(
        runtime._commit_direct_stage,
        cutlass=scalar,
        cute=SimpleNamespace(
            arch=SimpleNamespace(
                mbarrier_arrive=lambda b, p, c: (
                    one_cta_events.append("arrive"),
                    one_cta_arrivals.append((b, p, c)),
                )
            )
        ),
        fence_release_shared_cluster=lambda: one_cta_events.append("fence_cluster"),
        mbar_arrive_relaxed_cluster=lambda *args: one_cta_events.append(
            "arrive_cluster"
        ),
    )
    commit_one_cta(0, one_cta_pipe, SimpleNamespace(index=1))
    assert one_cta_events == ["arrive"]
    assert one_cta_arrivals == [(("stage", 1), None, 32)]

    # Every pair of both sides belongs to one thread, which reports a change
    # for exactly the pairs the blocked tensors change.
    def which(side):
        return 0 if side is sides[0] else 1

    for n in (0, 1):
        owned = [i for _, _, pairs, _ in folds for s, i, _, _ in pairs if which(s) == n]
        assert sorted(owned) == list(range(before[n].size))
    changes = [
        any(before[which(s)][i] != after[which(s)][i] for s, i, _, _ in pairs)
        for _, _, pairs, _ in folds
    ]
    assert [changed != 0 for changed, _, _, _ in folds] == changes
    votes = [any(changes[lane] for lane in warp) for warp in warps]
    assert True in votes and False in votes
    lane = SimpleNamespace(index=0)
    fenced: list[int] = []
    synced: list[int] = []

    def vote(predicate):
        assert predicate == changes[lane.index]
        return votes[lane.index // 32]

    fold_changed = _host_transform(
        runtime._fold_changed_pairs,
        cutlass=scalar,
        cute=SimpleNamespace(
            arch=SimpleNamespace(
                vote_any_sync=vote,
                fence_view_async_shared=lambda: fenced.append(lane.index),
                sync_warp=lambda: synced.append(lane.index),
            )
        ),
        _direct_scale_fold=fold,
    )
    # Cluster mode omits the CTA-only async fence (lane 0 issues the cluster
    # release after sync_warp) while still synchronizing the folding warps.
    for index, call in enumerate(folds):
        lane.index = index
        fold_changed(*call)
    expected_lanes = [i for i in range(threads) if votes[i // 32]]
    assert fenced == []
    assert synced == expected_lanes
    assert sides[0].sf_pairs == staged(after[0])
    assert sides[1].sf_pairs == staged(after[1])
    assert sides[0].words64 == staged(placed(data_a, valid_a))
    assert sides[1].words64 == staged(placed(data_b, local_b))

    # One-CTA mode keeps fence_view_async_shared before sync_warp.
    fenced.clear()
    synced.clear()
    fold_changed_noop = _host_transform(
        runtime._fold_changed_pairs,
        cutlass=scalar,
        cute=SimpleNamespace(
            arch=SimpleNamespace(
                vote_any_sync=vote,
                fence_view_async_shared=lambda: fenced.append(lane.index),
                sync_warp=lambda: synced.append(lane.index),
            )
        ),
        _direct_scale_fold=lambda *args: None,
    )
    for index, (changed, stage, pairs, _) in enumerate(folds):
        lane.index = index
        fold_changed_noop(changed, stage, pairs, False)
    assert fenced == expected_lanes
    assert synced == expected_lanes


def test_direct_sides_fold_behind_one_vote_and_commit_once_per_warp() -> None:
    """Two direct sides have nothing to transpose, and real scales carry no
    sign: their stage (``_fold_direct_stage``) waits for the raw stage only
    (TMA loaded the K-major stage in place once the MMA had released it),
    stores and (on one CTA) fences only behind the warp's vote, and commits
    with one arrival that counts for the warp's 32 lanes -- at cluster scope
    on a CTA pair so the leader's 2-CTA MMA acquires both CTAs' shared memory."""
    stage = inspect.getsource(runtime._fold_direct_stage)
    body = stage.split('"""')[2]
    waits = re.findall(
        r"_spin_wait\(|raw_pipe\.consumer_wait\(|ab_pipe\.producer_acquire\(", body
    )
    assert waits == ["_spin_wait(", "raw_pipe.consumer_wait("]
    assert "fence_view_async_shared" not in body and "producer_commit" not in body
    order = [
        body.index(call)
        for call in (
            "raw_pipe.consumer_wait(",
            "_direct_scale_load(",
            "_fold_changed_pairs(",
            "_commit_direct_stage(",
            "raw_pipe.consumer_release(",
        )
    ]
    assert order == sorted(order)
    fold = inspect.getsource(runtime._fold_changed_pairs).split('"""')[2]
    order = [
        fold.index(call)
        for call in (
            "if cute.arch.vote_any_sync(",
            "_direct_scale_fold(",
            "if cutlass.const_expr(not cluster):",
            "cute.arch.fence_view_async_shared()",
            "cute.arch.sync_warp()",
        )
    ]
    assert order == sorted(order)
    commit = inspect.getsource(runtime._commit_direct_stage).split('"""')[2]
    assert re.search(
        r"if ttid % 32 == 0:.*"
        r"if cutlass\.const_expr\(ab_pipe\.producer_mask is not None\):.*"
        r"fence_release_shared_cluster\(\).*"
        r"mbar_arrive_relaxed_cluster\(\s*"
        r"full\.get_barrier\(ab_state\.index\), ab_pipe\.producer_mask, 32\s*\).*"
        r"else:.*"
        r"cute\.arch\.mbarrier_arrive\(\s*"
        r"full\.get_barrier\(ab_state\.index\), ab_pipe\.producer_mask, 32\s*\)",
        commit,
        re.DOTALL,
    )
    tile_loop = inspect.getsource(runtime.Sm100BlockScaledGemm._tile_loop)
    # Transposing sides keep the stage that writes every K-major word.
    assert re.search(
        r"fold_stage = \(\s*_transform_stage\s*"
        r"if cutlass\.const_expr\(lhs_transpose or rhs_transpose\)\s*"
        r"else _fold_direct_stage\s*\)",
        tile_loop,
    )
    # Leader's MMA warp acquires ``ab_pipe`` at cluster scope on ``paired_direct``.
    mma_start = tile_loop.index("if warp == 4:")
    mma_warp = tile_loop[
        mma_start : tile_loop.index("c_pipe.producer_tail(", mma_start)
    ]
    assert re.search(
        r"if cutlass\.const_expr\(\s*self\.paired_direct\s+or\b.*"
        r"mbar_wait_shared_cluster\(\s*ab_pipe\.producer_get_barrier\(state\), state\.phase\s*\)",
        mma_warp,
        re.DOTALL,
    )
