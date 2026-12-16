"""The bookkeeping of the Metal autotuner's GPU timer
(``helion._compiler.metal.autotune``) with a stand-in feed and stand-in
samples, so no GPU is needed: how feeds and sample counts are sized, which
samples count, what the feed learns its rate from, and when the timer
synchronizes."""

from __future__ import annotations

import collections
import functools
import inspect
import math
import statistics
import unittest
from unittest.mock import patch

import pytest
import torch

from helion._compiler.metal import autotune as metal_autotune
from helion._compiler.metal import metal_jit
from helion._compiler.metal.metal_launcher import default_metal_launcher
from helion._testing import skipUnlessBackends
from helion.autotuner.base_search import PopulationBasedSearch

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_Session = metal_autotune._Session


def _stub_feed(rate: float = 10.0) -> metal_autotune._Feed:
    """A ``_Feed`` that has measured ``rate`` iterations per microsecond, with
    no shader: ``run`` does nothing."""
    feed = object.__new__(metal_autotune._Feed)
    feed._rates = collections.deque([rate], maxlen=metal_autotune._RECENT_RATES)
    feed.sink = torch.zeros(4)
    feed.run = lambda iters, tensors=(): None  # type: ignore[method-assign]
    return feed


class _StubEvent:
    """An event whose span to any other reads ``ms``, or raises ``error``."""

    def __init__(self, ms: float = 0.5, error: str | None = None) -> None:
        self.ms = ms
        self.error = error

    def record(self) -> None:
        pass

    def wait(self) -> None:
        pass

    def elapsed_time(self, end: object) -> float:
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.ms

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True


class _StubSample:
    """A finished sample: the host took ``host_ms`` to queue a feed of
    ``feed_iters`` and the call, which the GPU ran in ``gpu``."""

    def __init__(
        self,
        candidate: metal_autotune._Candidate,
        feed_iters: int,
        host_ms: float,
        gpu: float | None = 0.01,
    ) -> None:
        self.candidate = candidate
        self.feed_iters = feed_iters
        self.host_ms = host_ms
        self._gpu = gpu
        self.end = _StubEvent()
        # As ``_Session._time`` takes it: bound when the candidate has tensors,
        # and the call's shaders bound them.
        self.bound = bool(candidate.tensors)
        self.ordered = self.bound

    def gpu_ms(self) -> float | None:
        return self._gpu

    def feed_ms(self, previous: object) -> float | None:
        return None


def _bind(candidate: metal_autotune._Candidate, tensors: list[torch.Tensor]) -> None:
    """Give ``candidate`` tensors for its feed to bind."""
    candidate.tensors = tensors
    candidate.storages = frozenset(t.untyped_storage().data_ptr() for t in tensors)


def _host(fn):  # type: ignore[no-untyped-def]
    """``fn`` dressed as a Helion Metal host function (its launches take
    ``default_metal_launcher``)."""

    def host(*args, _launcher=default_metal_launcher):  # type: ignore[no-untyped-def]
        return fn(*args)

    return host


def _session(feed: metal_autotune._Feed | None = None) -> metal_autotune._Session:
    session = _Session([lambda: None], feed=feed or _stub_feed())
    session.wait_gap = 0.0  # as measured: readings behind the wait need it
    return session


def _planned(feed_ms: float = 1.0, gpu_ms: float = 0.0):  # type: ignore[no-untyped-def]
    """A stand-in for ``_Session.start`` that plans every candidate's samples
    and records the warm-up it was asked for."""
    asked: list[float] = []

    def start(session: metal_autotune._Session, warm_ms: float) -> None:
        asked.append(warm_ms)
        for candidate in session.candidates:
            candidate.feed_ms = feed_ms
            candidate.gpu_ms = gpu_ms

    return start, asked


class TestMetalAutotuneTimingPlan(unittest.TestCase):
    def test_feed_covers_the_host_within_bounds(self) -> None:
        """A feed lasts ``_FEED_MARGIN`` times the host's time to queue a
        call, plus the commit slack, but never less than ``_MIN_FEED_MS`` nor
        more than ``_MAX_FEED_MS``: long feeds of compute alone slow the
        memory-bound kernels that follow them."""
        feed_ms_for = _Session._feed_ms_for
        self.assertEqual(feed_ms_for(0.01), metal_autotune._MIN_FEED_MS)
        self.assertAlmostEqual(
            feed_ms_for(0.2),
            metal_autotune._FEED_MARGIN * 0.2 + metal_autotune._COMMIT_SLACK_MS,
        )
        self.assertEqual(feed_ms_for(5.0), metal_autotune._MAX_FEED_MS)

    def test_sample_budget(self) -> None:
        """``rep`` is a budget in milliseconds of GPU time, spent in whole
        groups of samples, within ``_MIN_SAMPLES`` to ``_MAX_SAMPLES``."""
        samples_for = metal_autotune._samples_for
        group = metal_autotune._GROUP
        self.assertEqual(samples_for(50, 1.0), group * 13)
        self.assertEqual(samples_for(50, 0.3), metal_autotune._MAX_SAMPLES)
        self.assertEqual(samples_for(50, 20.0), metal_autotune._MIN_SAMPLES)

    def test_round_budget(self) -> None:
        """``repeat`` counts calls per candidate (one per round) and
        ``max_total_ms`` caps the GPU time of the rounds, within
        ``_MIN_ROUNDS`` to ``_MAX_ROUNDS``."""
        rounds_for = metal_autotune._rounds_for
        self.assertEqual(rounds_for(20, 1.0, None), 20)
        self.assertEqual(rounds_for(20_000, 1.0, None), metal_autotune._MAX_ROUNDS)
        self.assertEqual(rounds_for(1, 1.0, None), metal_autotune._MIN_ROUNDS)
        self.assertEqual(rounds_for(20_000, 4.0, 100.0), 25)
        self.assertEqual(rounds_for(20_000, 4.0, 1.0), metal_autotune._MIN_ROUNDS)

    def test_rebenchmark_can_bind_its_budget(self) -> None:
        """``BaseSearch.rebenchmark`` binds ``max_total_ms`` with
        ``functools.partial`` and passes ``repeat`` and ``desc``; a hook that
        does not take them fails every final verification."""
        bench = functools.partial(
            metal_autotune.interleaved_bench_metal, max_total_ms=100.0
        )
        params = inspect.signature(bench).parameters
        for name in ("repeat", "desc", "max_total_ms"):
            self.assertIn(name, params)

    def test_do_bench_spends_its_budgets(self) -> None:
        """``warmup`` reaches the warm-up (never under ``_WARM_MS``), ``rep``
        sizes the samples, and the readings are summarized as asked."""
        start, asked = _planned(feed_ms=1.0)
        queued: list[object] = []

        def sample(session: metal_autotune._Session, candidate) -> None:  # type: ignore[no-untyped-def]
            queued.append(candidate)
            candidate.fed.append(float(len(queued)))

        with (
            patch.object(metal_autotune, "_GPU_EVENT_TIMESTAMPS", True),
            patch.object(metal_autotune, "_feed", _stub_feed),
            patch.object(_Session, "start", start),
            patch.object(_Session, "sample", sample),
            patch.object(_Session, "flush", lambda session: None),
        ):
            ms = metal_autotune.do_bench_metal(lambda: None, warmup=100, rep=20)
            metal_autotune.do_bench_metal(lambda: None, warmup=1, rep=20)
        samples = metal_autotune._samples_for(20, 1.0)
        self.assertEqual(asked, [100, metal_autotune._WARM_MS])
        self.assertEqual(len(queued), 2 * samples)
        group = metal_autotune._GROUP
        self.assertEqual(ms, 1 + group * (samples // group - 1) / 2)

    def test_interleaved_honors_max_total_ms(self) -> None:
        """The rounds of all candidates spend at most ``max_total_ms`` of GPU
        time, above ``_MIN_ROUNDS``; a candidate with enough fed samples is
        not topped up."""
        start, _ = _planned(feed_ms=1.0)
        counts: collections.Counter[int] = collections.Counter()

        def sample(session: metal_autotune._Session, candidate) -> None:  # type: ignore[no-untyped-def]
            counts[id(candidate)] += 1
            candidate.fed.append(1.0)

        with (
            patch.object(metal_autotune, "_GPU_EVENT_TIMESTAMPS", True),
            patch.object(metal_autotune, "_feed", _stub_feed),
            patch.object(_Session, "start", start),
            patch.object(_Session, "sample", sample),
            patch.object(_Session, "flush", lambda session: None),
        ):
            times = metal_autotune.interleaved_bench_metal(
                [lambda: None, lambda: None], repeat=20_000, max_total_ms=24.0
            )
        self.assertEqual(times, [1.0, 1.0])
        self.assertEqual(sorted(counts.values()), [12, 12])

    def test_old_pytorch_times_batches_on_the_wall_clock(self) -> None:
        """Before PyTorch 2.15 MPS events do not time the GPU: batches of
        back-to-back calls are timed on the wall clock instead, long enough to
        amortize their two synchronizations, in rounds planned from the
        measured length of a round; ``repeat`` counts calls, so a round of
        batches of 512 calls spends 512 of it."""
        fast, slow = (lambda: None), (lambda: None)
        per_call = {fast: 0.005, slow: 20.0}
        sync_ms = 0.25

        def batch_ms(fn, calls):  # type: ignore[no-untyped-def]
            return per_call[fn] + sync_ms / calls

        seen: list[tuple[float, int]] = []

        def rounds_for(round_ms: float, calls: int) -> int:
            seen.append((round_ms, calls))
            return 3

        most = metal_autotune._MAX_BATCH_CALLS
        with patch.object(metal_autotune, "_batch_ms", batch_ms):
            self.assertEqual(metal_autotune._calls_per_batch(slow), 1)
            self.assertEqual(metal_autotune._calls_per_batch(fast), most)
            samples = metal_autotune._wall_clock_samples([fast, slow], 1.0, rounds_for)
            with patch.object(metal_autotune, "_GPU_EVENT_TIMESTAMPS", False):
                ms = metal_autotune.do_bench_metal(slow, warmup=1, rep=100)
                times = metal_autotune.interleaved_bench_metal(
                    [fast, slow], repeat=60, max_total_ms=200.0
                )
        self.assertEqual([len(s) for s in samples], [3, 3])
        round_ms, calls = seen[0]
        self.assertAlmostEqual(
            round_ms, most * batch_ms(fast, most) + batch_ms(slow, 1)
        )
        self.assertEqual(calls, most)
        self.assertAlmostEqual(ms, batch_ms(slow, 1))
        self.assertAlmostEqual(times[0], batch_ms(fast, most))
        self.assertAlmostEqual(times[1], batch_ms(slow, 1))

    def test_rejects_an_unknown_return_mode(self) -> None:
        """Summarizing is delegated to the shared fallback, so only the
        argument check is Metal's to make."""
        with self.assertRaises(AssertionError):
            metal_autotune.do_bench_metal(lambda: None, return_mode="bogus")


class TestMetalAutotuneTimingSamples(unittest.TestCase):
    def test_a_sample_counts_when_the_host_beat_its_feed(self) -> None:
        """A sample counts only when the host finished queueing the call,
        with slack, before the shortest time its feed could take; then the
        call never waited on the host.  A sample that may have grows its
        candidate's feed to cover the host time it saw."""
        session = _session(_stub_feed(rate=10.0))
        (candidate,) = session.candidates
        iters = 10_000
        shortest = iters / (1000 * 10.0 * metal_autotune._RATE_MARGIN)
        self.assertEqual(session.feed.min_ms(iters), shortest)
        slack = metal_autotune._COMMIT_SLACK_MS
        session._read(_StubSample(candidate, iters, shortest - slack - 0.01), 0.02)
        self.assertEqual(candidate.fed, [0.02])
        self.assertEqual(candidate.unfed, [])

        host = shortest - slack + 0.01
        session._read(_StubSample(candidate, iters, host), 0.04)
        self.assertEqual(candidate.fed, [0.02])
        self.assertEqual(candidate.unfed, [0.04])
        self.assertEqual(candidate.feed_ms, _Session._feed_ms_for(host))

    def test_a_call_keeps_its_bindings_only_when_its_dispatches_prove_them(
        self,
    ) -> None:
        """A call runs after a feed that binds its tensors only when every
        shader it dispatches binds one of them and it runs no other GPU work:
        a kernel whose shader reads none of its arguments, a call that
        launches nothing through Helion, and one that also runs an operator
        on the GPU (a fill, a copy) are ordered by the wait."""
        x, y, out = torch.zeros(4), torch.zeros(4), torch.zeros(4)
        storages = frozenset(t.untyped_storage().data_ptr() for t in (x, y))
        ordered_by = metal_autotune._ordered_by
        self.assertTrue(ordered_by([[x, out, 1.0]], False, storages))
        self.assertTrue(ordered_by([[x, out], [out, y[1:]]], False, storages))
        self.assertFalse(ordered_by([[out, 1.0]], False, storages))
        self.assertFalse(ordered_by([[x, out], [out]], False, storages))
        self.assertFalse(ordered_by([], False, storages))
        self.assertFalse(ordered_by([[x, out]], True, storages))

        aten = torch.ops.aten
        launches = metal_autotune._launches_gpu_work
        for op in (
            aten.empty.memory_format,
            aten.empty_like.default,
            aten.view.default,
            aten.as_strided.default,
            aten.detach.default,
            aten._unsafe_view.default,
        ):
            self.assertFalse(launches(op), op)
        for op in (
            aten.zero_.default,
            aten.fill_.Scalar,
            aten.copy_.default,
            aten.clone.default,
            aten.add.Tensor,
        ):
            self.assertTrue(launches(op), op)

    def test_the_proof_records_one_call(self) -> None:
        """The proof makes one call while the Metal launches record what their
        shaders bind (here a stand-in launch adds a record)."""
        x, out = torch.zeros(4), torch.zeros(4)

        def launch(*bound: object) -> None:
            seen = metal_jit._DISPATCHES.get()
            assert seen is not None
            seen.append(list(bound))

        calls: list[int] = []

        def reads_x() -> None:
            calls.append(1)
            launch(x, out)

        def reads_nothing() -> None:
            launch(out)

        candidate = metal_autotune._Candidate(_host(reads_x), [x])
        self.assertTrue(metal_autotune._proven(candidate))
        self.assertEqual(calls, [1])
        for fn in (_host(reads_nothing), reads_x):  # not a Helion host function
            self.assertFalse(metal_autotune._proven(metal_autotune._Candidate(fn, [x])))
        self.assertIsNone(metal_jit._DISPATCHES.get())

    def test_only_helion_calls_can_be_proven(self) -> None:
        """The proof holds for calls whose GPU work it can see: a Helion Metal
        host function, a partial of one, or the autotuner's rebenchmark
        wrapper of such a partial; not a plain function, any other closure
        (it may launch a shader of its own), or a partial of anything else."""
        x = torch.zeros(4)
        host = _host(lambda *args: None)
        member = functools.partial(host, x)

        def wrapped() -> object:
            return member()

        module, qualname = metal_autotune._REBENCHMARK_WRAPPER

        def closure() -> object:
            return member()

        wrapped.__module__ = module
        wrapped.__qualname__ = f"BaseSearch.rebenchmark.<locals>.{qualname}"
        own_launcher = functools.partial(host, x, _launcher=lambda *a, **k: None)

        def wrapped_own() -> object:
            return own_launcher()

        wrapped_own.__module__ = module
        wrapped_own.__qualname__ = wrapped.__qualname__

        class Sneaky(functools.partial):  # its __call__ may launch work of its own
            pass

        helion_call = metal_autotune._helion_call
        self.assertFalse(helion_call(Sneaky(host, x)))
        for fn in (
            host,
            member,
            wrapped,
            functools.partial(host, x, _launcher=default_metal_launcher),
        ):
            self.assertTrue(helion_call(fn), fn)
        for fn in (
            lambda: None,
            closure,
            functools.partial(torch.mm, x, x),
            own_launcher,
            wrapped_own,
        ):
            self.assertFalse(helion_call(fn), fn)

    def test_the_rebenchmark_wrapper_is_where_the_proof_looks(self) -> None:
        """``BaseSearch.rebenchmark`` still defines the wrapper the proof
        recognizes (a renamed one would take the wait: correct, but not what
        the final verification of Helion kernels should do)."""
        module, qualname = metal_autotune._REBENCHMARK_WRAPPER

        def nested(code, name):  # type: ignore[no-untyped-def]
            return [
                c for c in code.co_consts if inspect.iscode(c) and c.co_name == name
            ]

        rebenchmark = PopulationBasedSearch.rebenchmark
        self.assertEqual(rebenchmark.__module__, module)
        outer, _, inner = qualname.split(".")
        self.assertTrue(
            any(nested(c, inner) for c in nested(rebenchmark.__code__, outer))
        )

    def test_a_call_behind_the_wait_follows_a_link(self) -> None:
        """Behind the wait a call is timed from a one-iteration marker, and a
        one-iteration link that binds the marker's buffer and the tensors
        found in the callable runs right ahead of the call, so the call's
        work in the link's encoder or on those tensors cannot start before
        the marker ends; a bound call follows its feed alone."""
        session = _session()
        (candidate,) = session.candidates
        log: list[object] = []

        class Event(_StubEvent):
            def record(self) -> None:
                log.append("record")

            def wait(self) -> None:
                log.append("wait")

        session.feed.run = lambda iters, tensors=(): log.append(  # type: ignore[method-assign]
            ("feed", iters, len(tensors))
        )
        candidate.fn = lambda: log.append("call")
        found = metal_autotune._Candidate(lambda: None, [torch.zeros(4)])
        found.fn = candidate.fn
        found.use_wait()  # its tensors stay found for the link
        with patch.object(metal_autotune, "_event", Event):
            session._time(candidate, 500)
            hidden = list(log)
            log.clear()
            session._time(found, 500)
            waited = list(log)
            log.clear()
            _bind(candidate, [torch.zeros(4)])
            session._time(candidate, 500)

        def behind_the_wait(found: int) -> list[object]:
            return [
                ("feed", 500, 0),
                "record",
                "wait",
                ("feed", 1, found),
                "record",
                ("feed", 1, found),
                "call",
                "record",
            ]

        self.assertEqual(hidden, behind_the_wait(0))
        self.assertEqual(waited, behind_the_wait(1))
        self.assertEqual(log, [("feed", 500, 1), "record", "call", "record"])

    def test_the_link_follows_the_marker_through_a_shared_buffer(self) -> None:
        """The marker and the link bind the same buffers, the tensors found
        in the callable and the sink in any slot left, so Metal orders the
        link after the marker even when the callable fills every slot."""
        session = _session()
        bound: list[list[torch.Tensor]] = []
        session.feed.run = (
            lambda iters, tensors=(): bound.append(  # type: ignore[method-assign]
                [*tensors[: metal_autotune._FEED_BINDINGS]]
            )
        )
        for count in (1, metal_autotune._FEED_BINDINGS):
            bound.clear()
            candidate = metal_autotune._Candidate(
                lambda: None, [torch.zeros(4) for _ in range(count)]
            )
            candidate.use_wait()
            with patch.object(metal_autotune, "_event", _StubEvent):
                session._time(candidate, 500)
            _, marker, link = bound
            self.assertEqual(len(marker), count)
            self.assertTrue(all(a is b for a, b in zip(marker, link, strict=True)))

    def test_a_timed_call_whose_dispatches_change_takes_the_wait(self) -> None:
        """Every bound call records what its shaders bind: one that binds none
        of the tensors its feed binds (the proof's call did) switches the
        session to the wait and drops its readings."""
        session = _session()
        (candidate,) = session.candidates
        x, out = torch.zeros(4), torch.zeros(4)
        binds = iter([[x, out], [out]])

        def call() -> None:  # a stand-in launch records what it binds
            seen = metal_jit._DISPATCHES.get()
            assert seen is not None
            seen.append(next(binds))

        candidate.fn = call
        _bind(candidate, [x])
        with patch.object(metal_autotune, "_event", _StubEvent):
            first = session._time(candidate, 10)
            second = session._time(candidate, 10)
        self.assertEqual((first.ordered, second.ordered), (True, False))
        candidate.fed = [0.5]
        session._pending = [first, second]
        with patch.object(metal_autotune, "synchronize_device", lambda: None):
            session.flush()
        self.assertEqual((candidate.tensors, candidate.fed), ([], []))
        self.assertEqual(session.switches, 1)

    def test_readings_behind_the_wait_are_net_of_its_gap(self) -> None:
        """The wait's gap is the median difference of the shortest of each
        group of one-iteration feeds timed behind the wait and ordered by a
        buffer the feed ahead binds; readings behind the wait are taken net
        of it (at least half their span), readings of bound calls as they
        are."""
        session = _session()
        (candidate,) = session.candidates
        # (bound, waited) pairs, two groups of two: the shortest of each mode
        # per group differ by 2us and 3us.
        spans = iter([0.003, 0.006, 0.004, 0.005, 0.0035, None, 0.005, 0.0065])
        queued: list[metal_autotune._Candidate] = []

        def queue(candidate, iters):  # type: ignore[no-untyped-def]
            queued.append(candidate)
            return _StubSample(candidate, iters, host_ms=0.0, gpu=next(spans))

        with (
            patch.object(session, "_time", queue),
            patch.object(metal_autotune, "synchronize_device", lambda: None),
            patch.object(metal_autotune, "_wait_for", lambda event: None),
            patch.object(metal_autotune, "_GROUP", 2),
            patch.object(metal_autotune, "_WAIT_GAP_GROUPS", 2),
        ):
            gap = session._measure_wait_gap()
        self.assertAlmostEqual(gap, 0.0025)
        # The stand-in call binds a buffer of its own, which the bound
        # samples' feed binds too and the waited ones' does not.
        self.assertEqual([len(c.tensors) for c in queued[:2]], [1, 0])
        self.assertIsNot(queued[0].tensors[0], session.feed.sink)

        session.wait_gap = None
        measured: list[int] = []

        def measure() -> float:
            measured.append(1)
            return gap

        waited = _StubSample(candidate, 10_000, host_ms=0.0)
        bound = _StubSample(candidate, 10_000, host_ms=0.0)
        waited.bound, bound.bound = False, True
        with patch.object(session, "_measure_wait_gap", measure):
            for sample, span in ((waited, 0.010), (waited, 0.003), (bound, 0.010)):
                session._read(sample, span)
        self.assertEqual(measured, [1])  # once, when a reading first needs it
        self.assertEqual(len(candidate.fed), 3)
        for got, want in zip(candidate.fed, (0.0075, 0.0015, 0.010), strict=True):
            self.assertAlmostEqual(got, want)

    def test_a_switch_during_top_up_completes_every_candidate_again(self) -> None:
        """A switch to the wait drops every candidate's readings, those of a
        candidate already complete included, so completion runs again for
        all of them."""
        session = metal_autotune._Session([lambda: None] * 2, feed=_stub_feed())
        session.wait_gap = None
        done, short = session.candidates
        for candidate in (done, short):
            _bind(candidate, [torch.zeros(4)])
        done.fed = [0.01] * 3
        unreadable = iter([True])

        def queue(candidate, iters):  # type: ignore[no-untyped-def]
            gpu = None if candidate is short and next(unreadable, False) else 0.01
            sample = _StubSample(candidate, 10_000, host_ms=0.0, gpu=gpu)
            sample.bound = bool(candidate.tensors)
            return sample

        with (
            patch.object(session, "_time", queue),
            patch.object(metal_autotune, "synchronize_device", lambda: None),
            patch.object(session, "_measure_wait_gap", lambda: 0.004),
        ):
            session.complete(3)
        self.assertEqual(session.switches, 1)
        for candidate in (done, short):
            self.assertEqual(candidate.tensors, [])
            # Read behind the wait, net of the gap measured after the switch.
            self.assertEqual([round(t, 6) for t in candidate.fed], [0.006] * 3)

    def test_a_session_changes_mode_as_a_whole(self) -> None:
        """Readings of one session compare in one mode: once any candidate is
        ordered by the wait, all are, and their readings so far are dropped."""
        session = metal_autotune._Session([lambda: None] * 2, feed=_stub_feed())
        session.wait_gap = 0.0
        first, second = session.candidates
        for candidate in (first, second):
            _bind(candidate, [torch.zeros(4)])
            candidate.fed = [0.5]
        session._pending = [
            _StubSample(first, 10, host_ms=0.0, gpu=None),
            _StubSample(second, 10, host_ms=0.0),
        ]
        with patch.object(metal_autotune, "synchronize_device", lambda: None):
            session.flush()
        for candidate in (first, second):
            self.assertEqual((candidate.tensors, candidate.fed), ([], []))
        first.tensors = [torch.zeros(4)]
        session._agree()
        self.assertEqual(first.tensors, [])

    def test_warm_up_synchronizes_like_the_samples(self) -> None:
        """The warm-up queues samples in segments of ``_SEGMENT_MS`` with a
        synchronization after each, so even a long one never boosts, and
        keeps none of its readings."""
        session = _session()
        (candidate,) = session.candidates
        syncs: list[int] = []
        queued: list[_StubSample] = []

        def queue(candidate, iters):  # type: ignore[no-untyped-def]
            queued.append(_StubSample(candidate, iters, host_ms=0.0, gpu=9.0))
            return queued[-1]

        with (
            patch.object(session, "_time", queue),
            patch.object(
                metal_autotune, "synchronize_device", lambda: syncs.append(len(queued))
            ),
        ):
            session.start(warm_ms=200.0)
        per_segment = int(metal_autotune._SEGMENT_MS // candidate.sample_ms)
        warm = len(queued) - 1  # after the probe
        self.assertEqual(warm, math.ceil(200.0 / candidate.sample_ms))
        self.assertEqual(syncs[:2], [1 + per_segment, 1 + 2 * per_segment])
        self.assertEqual(syncs[-1], len(queued))
        self.assertEqual((candidate.fed, candidate.unfed), ([], []))

    def test_readings_are_the_shortest_of_each_group(self) -> None:
        """A reading is the shortest of ``_GROUP`` samples in a row (feeds
        only add time to a call); fed samples alone make the readings, and a
        callable that is never fed (one that waits on the GPU itself) is read
        from all its samples rather than not at all."""
        group = metal_autotune._GROUP
        candidate = metal_autotune._Candidate(lambda: None)
        self.assertEqual(candidate.times(), [math.inf])
        candidate.unfed = [0.3, 0.2]
        self.assertEqual(candidate.times(), [0.2])
        candidate.fed = [5.0 + i for i in range(2 * group + 1)]
        candidate.fed[1] = 1.0
        self.assertEqual(candidate.times(), [1.0, 5.0 + group])

    def test_feed_is_sized_and_bounded_by_the_median_rate(self) -> None:
        """Feeds are sized at the median of the recent rates (a GPU's rate
        depends on its cores and clock), and the median with margin keeps
        ``min_ms`` a lower bound on a feed's duration that a few short spans
        cannot move."""
        feed = _stub_feed(rate=10.0)
        margin = metal_autotune._RATE_MARGIN
        feed.timed(10_000, 5.0)  # 2 iterations per microsecond
        self.assertEqual(feed.iters_for(0.5), 3_000)
        self.assertAlmostEqual(feed.min_ms(20_000), 20 / (6 * margin))
        feed.timed(20_000, 1.0)
        feed.timed(20_000, None)
        feed.timed(20_000, 0.0)
        feed.timed(100, metal_autotune._MIN_TIMED_FEED_MS / 2)  # its dispatch
        self.assertEqual(feed.iters_for(0.5), 5_000)
        self.assertAlmostEqual(feed.min_ms(20_000), 2.0 / margin)

    def test_feed_rate_needs_neighbors_in_certain_order(self) -> None:
        """The span from one call's end to the next sample's feed's end is
        read when the two candidates share a storage that feed binds, not for
        a sample ordered by an event wait; Metal ran the feed after the call
        only when it binds a storage the call's shaders bound, not one the
        candidates share but the call never bound.  A feed that ended first
        spans 0."""
        x, a_own, b_own = torch.zeros(4), torch.zeros(4), torch.zeros(4)
        a = metal_autotune._Candidate(lambda: None, [x, a_own])
        b = metal_autotune._Candidate(lambda: None, [x[1:], b_own])
        c = metal_autotune._Candidate(lambda: None, [torch.zeros(4)])

        def sample(candidate, bound=True, end=None, bound_by_shaders=None):  # type: ignore[no-untyped-def]
            dispatched = (
                candidate.storages
                if bound_by_shaders is None
                else metal_autotune._storages_bound([bound_by_shaders])
            )
            return metal_autotune._Sample(
                candidate,
                10,
                _StubEvent(0.4),
                end or _StubEvent(0.6),
                0.0,
                bound,
                bound,
                dispatched,
            )

        self.assertEqual(sample(b).feed_ms(sample(a)), 0.6)
        self.assertTrue(sample(b).follows(sample(a, bound_by_shaders=[x])))
        # ``a``'s shaders bound only its own tensor: nothing orders b's feed,
        # whose span is still read.
        only_own = sample(a, bound_by_shaders=[a_own])
        self.assertFalse(sample(b).follows(only_own))
        self.assertEqual(sample(b).feed_ms(only_own), 0.6)
        self.assertIsNone(sample(c).feed_ms(sample(a)))
        self.assertIsNone(sample(a, bound=False).feed_ms(sample(a)))
        reversed_end = _StubEvent(
            error="End event 9 was not recorded after start event 8"
        )
        self.assertEqual(sample(b).feed_ms(sample(a, end=reversed_end)), 0.0)

    def test_a_feed_after_a_call_teaches_its_rate_however_fast(self) -> None:
        """A feed that ran after a call teaches its rate, a faster one than the
        recent median allows included, so the rates follow a GPU whose clock
        rose; only a span under ``_BESIDE_FRACTION`` of the feed's shortest
        time, or a feed that ended first, shows a feed that ran beside the
        call, and teaches nothing."""
        feed = _stub_feed(rate=10.0)
        x = torch.zeros(4)
        candidate = metal_autotune._Candidate(lambda: None, [x])

        def pair(span: float, error: str | None = None):  # type: ignore[no-untyped-def]
            def sample(end: _StubEvent) -> metal_autotune._Sample:
                return metal_autotune._Sample(
                    candidate,
                    10_000,
                    _StubEvent(),
                    end,
                    0.0,
                    True,
                    True,
                    candidate.storages,
                )

            return sample(_StubEvent(ms=span, error=error)), sample(_StubEvent())

        self.assertTrue(feed.ran_after(*pair(1.0)))
        # 15 iterations/us, past the margin: learned, never marked.
        for _ in range(metal_autotune._RECENT_RATES):
            self.assertTrue(feed.ran_after(*pair(10_000 / 15_000)))
        self.assertAlmostEqual(statistics.median(feed._rates), 15.0)
        cutoff = metal_autotune._BESIDE_FRACTION * feed.min_ms(10_000)
        rates = list(feed._rates)
        self.assertFalse(feed.ran_after(*pair(cutoff * 0.99)))
        reversed_error = "End event 9 was not recorded after start event 8"
        self.assertFalse(feed.ran_after(*pair(0.0, reversed_error)))
        self.assertEqual(list(feed._rates), rates)  # the marked spans teach nothing
        self.assertTrue(feed.ran_after(*pair(cutoff * 1.01)))
        self.assertNotEqual(list(feed._rates), rates)

    def test_a_pair_metal_does_not_order_is_judged_at_the_whole_feed(self) -> None:
        """A pair whose candidates share a storage the call's shaders never
        bound may well overlap: a span under the feed's whole shortest time
        marks it (where a pair Metal orders passes down to
        ``_BESIDE_FRACTION`` of it), and it teaches nothing."""
        feed = _stub_feed(rate=10.0)
        x, own = torch.zeros(4), torch.zeros(4)
        other = metal_autotune._Candidate(lambda: None, [x, own])
        after = metal_autotune._Candidate(lambda: None, [x])

        def pair(span: float, bound_by_shaders: torch.Tensor):  # type: ignore[no-untyped-def]
            dispatched = frozenset([bound_by_shaders.untyped_storage().data_ptr()])
            previous = metal_autotune._Sample(
                other,
                5_000,
                _StubEvent(),
                _StubEvent(ms=span),
                0.0,
                True,
                True,
                dispatched,
            )
            sample = metal_autotune._Sample(
                after,
                5_000,
                _StubEvent(),
                _StubEvent(),
                0.0,
                True,
                True,
                after.storages,
            )
            return previous, sample

        self.assertAlmostEqual(feed.min_ms(5_000), 0.4)  # 10 iterations/us
        rates = list(feed._rates)
        self.assertFalse(feed.ran_after(*pair(0.25, own)))  # not ordered
        self.assertTrue(feed.ran_after(*pair(0.45, own)))
        self.assertEqual(list(feed._rates), rates)
        self.assertTrue(feed.ran_after(*pair(0.25, x)))  # ordered: learned
        self.assertNotEqual(list(feed._rates), rates)

    def test_only_reversed_events_are_unreadable(self) -> None:
        """A span whose end came first (or is empty) is unreadable; any other
        error from the events, such as a failed command buffer, propagates."""
        elapsed = metal_autotune._elapsed_ms
        reversed_error = "End event 4 was not recorded after start event 3"
        self.assertIsNone(elapsed(_StubEvent(error=reversed_error), _StubEvent()))
        self.assertIsNone(elapsed(_StubEvent(ms=0.0), _StubEvent()))
        self.assertEqual(elapsed(_StubEvent(ms=0.25), _StubEvent()), 0.25)
        with self.assertRaisesRegex(RuntimeError, "Command buffer failed"):
            elapsed(_StubEvent(error="Command buffer failed"), _StubEvent())

    def test_an_event_that_never_signals_falls_back_to_a_synchronization(
        self,
    ) -> None:
        """Waiting for a queued sample polls its event; past the time limit a
        synchronization takes over, which raises the error of a command buffer
        that failed before it signaled."""
        clock = iter(range(100))

        class Silent(_StubEvent):
            def query(self) -> bool:
                return False

        def failed() -> None:
            raise RuntimeError("Command buffer failed")

        with (
            patch.object(
                metal_autotune.time, "perf_counter", lambda: float(next(clock))
            ),
            patch.object(metal_autotune, "synchronize_device", failed),
            self.assertRaisesRegex(RuntimeError, "Command buffer failed"),
        ):
            metal_autotune._wait_for(Silent())

    def test_queued_work_is_flushed_before_the_boost(self) -> None:
        """The timer synchronizes once ``_SEGMENT_MS`` of work is queued,
        which keeps every sample out of the boost that ~100ms of
        uninterrupted load brings, and again at the end."""
        session = _session()
        (candidate,) = session.candidates
        candidate.gpu_ms = 9.0
        candidate.feed_ms = 1.0  # 10ms per sample
        per_segment = int(metal_autotune._SEGMENT_MS // candidate.sample_ms)
        queued: list[_StubSample] = []
        syncs: list[int] = []

        def queue(candidate: metal_autotune._Candidate, iters: int) -> _StubSample:
            queued.append(_StubSample(candidate, iters, host_ms=0.0))
            return queued[-1]

        with (
            patch.object(session, "_time", queue),
            patch.object(
                metal_autotune, "synchronize_device", lambda: syncs.append(len(queued))
            ),
        ):
            for _ in range(2 * per_segment + 1):
                session.sample(candidate)
            session.flush()
        self.assertEqual(syncs, [per_segment, 2 * per_segment, 2 * per_segment + 1])
        self.assertEqual(len(candidate.fed), 2 * per_segment + 1)

    def test_complete_tops_up_fed_samples(self) -> None:
        """A candidate short of fed samples is sampled again until it has
        enough, at most as many more times as it wants."""
        session = _session()
        (candidate,) = session.candidates
        fed = iter([False, True, True, True])
        with (
            patch.object(
                session,
                "_time",
                lambda candidate, iters: _StubSample(
                    candidate, iters, host_ms=0.0 if next(fed) else 10.0
                ),
            ),
            patch.object(metal_autotune, "synchronize_device", lambda: None),
        ):
            session.complete(3)
        self.assertEqual(len(candidate.fed), 2)
        self.assertEqual(len(candidate.unfed), 1)


if __name__ == "__main__":
    unittest.main()
