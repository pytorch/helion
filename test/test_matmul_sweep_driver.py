"""The matmul sweep's driver, on CPU: nvidia-smi and the workers are faked."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.cute import compare_example_backends as compare
from benchmarks.cute import matmul_sweep as sweep
import pytest

pytestmark = pytest.mark.cpu_only


def _driver(
    monkeypatch, tmp_path, apps, *, cells=1, gpus="0", provider="torch", worker=None
):
    """``run``'s arguments for ``provider`` jobs of ``cells`` cells, which are
    returned in the order the lanes take them. nvidia-smi is faked: it names
    GPU ``N`` ``GPU-N``, and ``apps()`` answers the compute-process query. So
    is the worker: it calls ``worker(option)`` with its options and writes an
    ``ok`` record; ``launched`` lists each one's cell and its options, with
    its environment under ``"env"``."""
    chosen = sorted(sweep.all_cells()[:cells], key=lambda cell: -cell.flops)
    launched: list[tuple[str, dict]] = []
    # What the driver did with each worker, in order (``ENDED``).
    ended: list[str] = []

    def fake_run(command, **kwargs):
        assert command[0] == "nvidia-smi"
        if "--query-gpu=uuid" in command:
            return SimpleNamespace(stdout=f"GPU-{command[command.index('-i') + 1]}\n")
        return SimpleNamespace(stdout=apps())

    def fake_popen(command, **kwargs):
        option = dict(zip(command[3::2], command[4::2], strict=True))
        launched.append((option["--cell"], {**option, "env": kwargs["env"]}))
        if worker is not None:
            worker(option)
        record = {"cell": option["--cell"], "provider": provider, "status": "ok"}
        Path(option["--json"]).write_text(json.dumps(record))
        return SimpleNamespace(pid=-1, wait=lambda: ended.append("reaped") or 0)

    monkeypatch.setattr(sweep.subprocess, "run", fake_run)
    monkeypatch.setattr(sweep.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sweep, "_wait_unreaped", lambda proc, timeout: ended.append("exited")
    )
    monkeypatch.setattr(sweep.os, "killpg", lambda pid, sig: ended.append("signalled"))
    args = SimpleNamespace(
        out=str(tmp_path / "out"),
        gpus=gpus,
        providers=provider,
        cells="^(" + "|".join(re.escape(cell.id) for cell in chosen) + ")$",
        effort="none",
        reps=1,
        timeout=10,
        redo=False,
        retry_errors=False,
        retry_wrong=False,
        share_gpus=False,
        pin_dir=None,
    )
    args.ended = ended
    return args, chosen, launched


# A worker's end: it has exited, its group is signalled, and only then is it
# reaped (its process id, the group's, is taken until that).
ENDED = ["exited", "signalled", "reaped"]


def test_a_worker_is_reaped_behind_the_signal_to_its_group(monkeypatch, tmp_path):
    args, (cell,), launched = _driver(monkeypatch, tmp_path, lambda: "")
    sweep.run(args)
    assert [name for name, _ in launched] == [cell.id]
    assert args.ended == ENDED


@pytest.mark.skipif(
    not all(
        hasattr(os, name)
        for name in ("waitid", "P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
    ),
    reason="os.waitid is missing (macOS before Python 3.13)",
)
def test_a_worker_that_exited_stays_unreaped_until_the_caller_reaps_it():
    """``_wait_unreaped`` on real children: the exited worker is still there
    to wait for, so its group can be signalled by its id, and a worker that
    runs on is a timeout."""
    quick = subprocess.Popen(["sh", "-c", "exit 3"], start_new_session=True)
    slow = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        sweep._wait_unreaped(quick, 30)
        assert quick.returncode is None
        os.killpg(quick.pid, signal.SIGKILL)
        assert quick.wait() == 3
        with pytest.raises(subprocess.TimeoutExpired):
            sweep._wait_unreaped(slow, 0.2)
    finally:
        for child in (quick, slow):
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    assert slow.returncode == -signal.SIGKILL


@pytest.mark.parametrize("driver", [sweep, compare])
def test_a_driver_refuses_a_sigchld_that_is_not_the_default(monkeypatch, driver):
    """With ``SIGCHLD`` ignored (inherited from whoever started the driver)
    the system reaps a worker by itself, and the id that the driver then
    signals as the worker's group may be another process's: refused before
    any worker starts."""
    monkeypatch.setattr(
        driver.signal,
        "getsignal",
        lambda number: signal.SIG_IGN if number == signal.SIGCHLD else None,
    )
    with pytest.raises(RuntimeError, match="default SIGCHLD"):
        driver._require_default_sigchld()
    monkeypatch.undo()
    driver._require_default_sigchld()


def test_stale_claims_are_removed_under_the_directory_lock(monkeypatch, tmp_path):
    """Of two drivers that start together over one directory, the second
    would remove, by what it read of a stale claim, the claim that the first
    linked in its place: the cleanup holds an exclusive lock on the
    directory. A claim whose owner is gone is removed and its job runs."""
    args, (cell,), launched = _driver(monkeypatch, tmp_path, lambda: "")
    out = Path(args.out)
    (out / "claims").mkdir(parents=True)
    claim = out / "claims" / f"{cell.id}__torch"
    claim.write_text("2147483646 gpu3\n")
    monkeypatch.setattr(sweep, "_pid_alive", lambda pid: pid != 2147483646)
    locked = []
    real_flock = fcntl.flock

    def flock(handle, operation):
        locked.append((Path(handle.name).name, operation, claim.exists()))
        real_flock(handle, operation)

    monkeypatch.setattr(sweep.fcntl, "flock", flock)
    sweep.run(args)
    assert locked == [("claims.lock", fcntl.LOCK_EX, True)]
    assert [name for name, _ in launched] == [cell.id]
    assert claim.read_text() == f"{os.getpid()} gpu0\n"


def test_a_claim_appears_with_its_owner(monkeypatch, tmp_path):
    """A claim is linked under its name from a file that already holds the
    driver's process id, so no run finds a claim without an owner, which it
    could not tell from a live one; the file it was linked from is gone."""
    args, (cell,), launched = _driver(monkeypatch, tmp_path, lambda: "")
    out = Path(args.out)
    linked = []
    real_link = os.link

    def link(source, target):
        linked.append((Path(source).read_text(), Path(target).name))
        real_link(source, target)

    monkeypatch.setattr(sweep.os, "link", link)
    sweep.run(args)
    owner = f"{os.getpid()} gpu0\n"
    assert linked == [(owner, f"{cell.id}__torch")]
    assert (out / "claims" / f"{cell.id}__torch").read_text() == owner
    assert not list((out / "pids").glob("claim-*"))


_real_sleep = time.sleep  # the tests replace ``time.sleep``, the lane's wait


def _gpu0_busy(queries: int = 20):
    """The compute processes nvidia-smi lists: one on GPU 0, for the first
    ``queries`` questions. A lane that went on waiting although it was stopped
    would then start its job, so such a test fails instead of spinning."""
    left = [queries]

    def apps() -> str:
        left[0] -= 1
        return "GPU-0, 123\n" if left[0] >= 0 else ""

    return apps


def _wait_for(condition) -> None:
    """Blocks a faked worker or sleep until the other lane got somewhere."""
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        _real_sleep(0.01)


def test_a_lane_stopped_while_it_waits_takes_no_job(monkeypatch, tmp_path):
    args, (cell,), launched = _driver(monkeypatch, tmp_path, _gpu0_busy())
    out = Path(args.out)
    # The stop arrives while the lane waits for the busy GPU.
    monkeypatch.setattr(
        sweep.time, "sleep", lambda seconds: (out / "stop-gpu0").write_text("")
    )
    sweep.run(args)
    assert launched == []
    assert list((out / "claims").iterdir()) == []
    assert not sweep.record_path(out, cell, "torch").exists()
    assert "busy with a foreign process; waiting" in (out / "driver.log").read_text()


def test_a_lane_on_a_busy_gpu_leaves_when_every_job_would_be_skipped(
    monkeypatch, tmp_path
):
    """Jobs that cannot run in this driver are dropped before the lane waits
    for its GPU: it does not wait in front of them."""
    args, cells, launched = _driver(
        monkeypatch, tmp_path, _gpu0_busy(), cells=2, provider="cute"
    )
    args.pin_dir = tmp_path / "pins"  # holds no record to pin
    args.pin_dir.mkdir()

    def no_wait(seconds):
        raise AssertionError("waited for a GPU with nothing to run")

    monkeypatch.setattr(sweep.time, "sleep", no_wait)
    sweep.run(args)
    assert launched == []
    log = (Path(args.out) / "driver.log").read_text()
    for cell in cells:
        assert f"SKIP  gpu0 {cell.id}__cute: no record to pin" in log


def test_a_record_to_pin_may_appear_while_earlier_jobs_run(monkeypatch, tmp_path):
    """Only the job a lane would take next is looked at: the pin directory
    can be the output of a sweep that is still running."""
    pins = tmp_path / "pins"
    pins.mkdir()

    def worker(option):
        if option["--cell"] == first.id:
            sweep.record_path(pins, second, "cute").write_text("{}")

    args, (first, second), launched = _driver(
        monkeypatch, tmp_path, lambda: "", cells=2, provider="cute", worker=worker
    )
    args.pin_dir = pins
    sweep.record_path(pins, first, "cute").write_text("{}")
    sweep.run(args)
    assert [cell for cell, _ in launched] == [first.id, second.id]
    assert launched[1][1]["--pin-from"] == str(sweep.record_path(pins, second, "cute"))
    assert "SKIP" not in (Path(args.out) / "driver.log").read_text()


def test_a_waiting_lane_takes_no_job_off_the_list(monkeypatch, tmp_path):
    """The lane of the busy GPU 0 keeps turning in its wait while the lane
    of GPU 1 works through the list.  The last job's record to pin is
    written while the job before it runs, with that job at the head of the
    list: only a lane that comes for a job looks at it."""
    pins = tmp_path / "pins"
    pins.mkdir()
    turns = [0]

    def worker(option):
        if option["--cell"] == first.id:
            # Not done before GPU 0's lane waits: it came for the first or
            # the second job, never for the last one.
            _wait_for(lambda: turns[0] >= 1)
        if option["--cell"] == middle.id:
            # Not done before GPU 0's lane has turned twice more.
            seen = turns[0]
            _wait_for(lambda: turns[0] >= seen + 2)
            sweep.record_path(pins, last, "cute").write_text("{}")

    args, (first, middle, last), launched = _driver(
        monkeypatch,
        tmp_path,
        _gpu0_busy(queries=10**6),
        cells=3,
        gpus="0,1",
        provider="cute",
        worker=worker,
    )
    args.pin_dir = pins
    for cell in (first, middle):
        sweep.record_path(pins, cell, "cute").write_text("{}")

    def sleep(seconds):
        turns[0] += 1
        _real_sleep(0.01)

    monkeypatch.setattr(sweep.time, "sleep", sleep)
    sweep.run(args)
    assert [cell for cell, _ in launched] == [first.id, middle.id, last.id]
    assert {option["env"]["CUDA_VISIBLE_DEVICES"] for _, option in launched} == {
        "GPU-1"
    }
    assert "SKIP" not in (Path(args.out) / "driver.log").read_text()


def test_a_waiting_lane_leaves_when_other_drivers_claimed_the_rest(
    monkeypatch, tmp_path
):
    """Another driver over the directory claims the job while this lane
    waits for its busy GPU: nothing is left to wait for."""
    args, (cell,), launched = _driver(monkeypatch, tmp_path, _gpu0_busy())
    out = Path(args.out)
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        (out / "claims" / f"{cell.id}__torch").write_text("1 gpu7\n")

    monkeypatch.setattr(sweep.time, "sleep", sleep)
    sweep.run(args)
    assert (launched, slept) == ([], [60])
    log = (out / "driver.log").read_text()
    assert f"SKIP  gpu0 {cell.id}__torch: claimed by another lane" in log


def test_out_as_pin_dir_is_refused(monkeypatch, tmp_path):
    """A job removes its old record before its worker starts: with the
    records to pin in ``--out`` itself it would delete what it replays."""
    args, (cell,), launched = _driver(
        monkeypatch, tmp_path, lambda: "", provider="cute"
    )
    out = Path(args.out)
    out.mkdir()
    record = sweep.record_path(out, cell, "cute")
    record.write_text(json.dumps({"cell": cell.id, "provider": "cute", "status": "ok"}))
    args.pin_dir = out
    args.redo = True
    with pytest.raises(ValueError, match="--pin-dir is --out"):
        sweep.run(args)
    assert launched == []
    assert json.loads(record.read_text())["status"] == "ok"


def test_a_lane_that_raises_fails_the_run(monkeypatch, tmp_path):
    args, _, _ = _driver(monkeypatch, tmp_path, lambda: "")

    def no_worker(command, **kwargs):
        raise OSError("cannot start the worker")

    monkeypatch.setattr(sweep.subprocess, "Popen", no_worker)
    # (The lane's own traceback goes to the thread's excepthook.)
    monkeypatch.setattr(sweep.threading, "excepthook", lambda hook_args: None)
    with pytest.raises(RuntimeError, match="1 of 1 lanes failed; gpu0"):
        sweep.run(args)
    log = (Path(args.out) / "driver.log").read_text()
    assert "LANE  gpu0 failed: OSError: cannot start the worker" in log
    assert "ALL LANES DONE" not in log


def test_an_unanswered_gpu_check_is_unknown_not_clean(monkeypatch, tmp_path):
    """nvidia-smi answers neither the first check before the job nor the one
    after it.  The lane waits and asks again before it starts anything: the
    GPU is not known to be free.  The check after the job stays unknown, in
    the record and in the summary."""
    answers = iter([None, "", None])

    def apps():
        answer = next(answers)
        if answer is None:
            raise subprocess.TimeoutExpired("nvidia-smi", 20)
        return answer

    args, (cell,), launched = _driver(monkeypatch, tmp_path, apps)
    out = Path(args.out)
    slept = []
    monkeypatch.setattr(sweep.time, "sleep", slept.append)
    sweep.run(args)
    assert slept == [60]
    assert (
        "gpu0: nvidia-smi did not answer; waiting" in (out / "driver.log").read_text()
    )
    # The job ran on the GPU the lane resolved, behind a check that answered.
    ((_, option),) = launched
    assert option["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-0"
    record = json.loads(sweep.record_path(out, cell, "torch").read_text())
    assert (record["foreign_at_start"], record["foreign_at_end"]) == ([], None)
    assert (record["driver_gpu"], record["driver_gpu_uuid"]) == ("0", "GPU-0")
    summary = SimpleNamespace(
        out=args.out, baseline_out=None, cells=args.cells, timer=None
    )
    sweep.summarize(summary)
    (row,) = json.loads((out / "summary.json").read_text())["rows"]
    assert (row["shared_gpu"], row["gpu_check_unknown"]) == (False, True)
    assert "(GPU check unknown)" in (out / "summary.md").read_text()
    # A record without the fields (a crash the driver wrote, an older sweep)
    # says nothing either way.
    path = sweep.record_path(out, cell, "torch")
    path.write_text(json.dumps({"cell": cell.id, "provider": "torch", "status": "ok"}))
    sweep.summarize(summary)
    (row,) = json.loads((out / "summary.json").read_text())["rows"]
    assert (row["shared_gpu"], row["gpu_check_unknown"]) == (False, False)
    assert "(GPU check unknown)" not in (out / "summary.md").read_text()
    # A truncated record keeps its place and its own status.
    path.write_text('{"cell": "')
    sweep.summarize(summary)
    assert sweep.load_records(out)[(cell.id, "torch")]["status"] == "unreadable"


def test_an_unanswered_gpu_check_can_be_shared_or_stopped(monkeypatch, tmp_path):
    """``--share-gpus`` starts the job behind a check that got no answer and
    records the None; without it a stop ends the wait."""

    def no_answer():
        raise subprocess.TimeoutExpired("nvidia-smi", 20)

    args, (cell,), launched = _driver(monkeypatch, tmp_path, no_answer)
    out = Path(args.out)
    monkeypatch.setattr(
        sweep.time, "sleep", lambda seconds: (out / "stop-gpu0").write_text("")
    )
    sweep.run(args)
    assert launched == []
    (out / "stop-gpu0").unlink()
    args.share_gpus = True
    sweep.run(args)
    assert len(launched) == 1
    record = json.loads(sweep.record_path(out, cell, "torch").read_text())
    assert (record["foreign_at_start"], record["foreign_at_end"]) == (None, None)


def _ran_on_gpu_1(args, cells, launched) -> None:
    """Every job ran once, on the GPU that was not stopped."""
    assert sorted(
        (cell, option["env"]["CUDA_VISIBLE_DEVICES"]) for cell, option in launched
    ) == sorted((cell.id, "GPU-1") for cell in cells)
    for cell in cells:
        path = sweep.record_path(Path(args.out), cell, "torch")
        record = json.loads(path.read_text())
        assert (record["status"], record["driver_gpu"]) == ("ok", "1")


def test_a_stopped_gpu_leaves_its_waiting_job_to_the_other_lane(monkeypatch, tmp_path):
    """``stop-gpu0`` takes GPU 0 out of the sweep and no job with it: its lane
    waits for the busy GPU without holding one, and the lane of GPU 1, still
    at its first job when the stop arrives, runs both."""
    stop = tmp_path / "out" / "stop-gpu0"
    args, cells, launched = _driver(
        monkeypatch,
        tmp_path,
        _gpu0_busy(),
        cells=2,
        gpus="0,1",
        # GPU 1's first job is not done before the stop.
        worker=lambda option: _wait_for(stop.exists),
    )

    def sleep(seconds):
        # GPU 0's lane waits; the stop arrives once GPU 1's job has started.
        _wait_for(lambda: launched)
        stop.write_text("")

    monkeypatch.setattr(sweep.time, "sleep", sleep)
    sweep.run(args)
    assert stop.exists()
    _ran_on_gpu_1(args, cells, launched)


def test_a_gpu_stopped_after_the_other_lane_left_loses_no_job(monkeypatch, tmp_path):
    """The lane of GPU 1 runs both jobs and leaves while the lane of GPU 0
    still waits for its busy GPU: the stop that then arrives for GPU 0 finds
    no job in its hands."""
    out = tmp_path / "out"
    stop = out / "stop-gpu0"

    def log() -> str:
        return (out / "driver.log").read_text()

    args, cells, launched = _driver(
        monkeypatch,
        tmp_path,
        _gpu0_busy(),
        cells=2,
        gpus="0,1",
        # GPU 1's first job is not done before GPU 0's lane waits.
        worker=lambda option: _wait_for(lambda: "gpu0 busy" in log()),
    )

    def sleep(seconds):
        # GPU 0's lane waits; the stop arrives once GPU 1's lane (``run``
        # names a lane's thread after its GPU) has run both jobs and left.
        _wait_for(
            lambda: (
                log().count("DONE  gpu1") == 2
                and all(thread.name != "gpu1" for thread in threading.enumerate())
            )
        )
        stop.write_text("")

    monkeypatch.setattr(sweep.time, "sleep", sleep)
    sweep.run(args)
    assert stop.exists()
    _ran_on_gpu_1(args, cells, launched)


def test_a_short_call_is_timed_in_long_batches() -> None:
    # A steady sample holds 1024 us of the single-replay estimate, up to
    # 128 calls a graph; a call that fills a sample keeps its single replays.
    assert sweep.steady_batch_calls(5.0) == 128
    assert sweep.steady_batch_calls(10.0) == 103
    assert sweep.steady_batch_calls(512.0) == 2
    assert sweep.steady_batch_calls(600.0) == 2
    assert sweep.steady_batch_calls(1024.0) == 1
    assert sweep.steady_batch_calls(2000.0) == 1
    # (no estimate: single replays)
    assert sweep.steady_batch_calls(0.0) == 1
    assert sweep.steady_batch_calls(float("nan")) == 1


def test_two_records_are_compared_by_a_timer_both_have() -> None:
    # ``steady_ms`` is the long-batch reading in a record that lists its
    # windows' ``steady_calls``.  A record made before the long batches holds
    # ``do_bench``'s own batches under that name, and one whose every window
    # fell back to them holds ``steady_short_ms`` alone: neither has a
    # ``steady_ms`` in the present sense, and a ratio takes the first timer
    # both of its records have.
    new = {
        "status": "ok",
        "steady_ms": 0.010,
        "steady_short_ms": 0.011,
        "steady_calls": [103] * 5,
        "bench_ms": 0.012,
    }
    old = {"status": "ok", "steady_ms": 0.0125, "bench_ms": 0.013}
    fallback = {"status": "ok", "steady_short_ms": 0.0115, "bench_ms": 0.012}
    assert sweep.TIMER_KEYS[:2] == ("steady_ms", "steady_short_ms")
    assert sweep.timer_ms(new, "steady_ms") == 0.010
    assert sweep.timer_ms(new, "steady_short_ms") == 0.011
    assert sweep.timer_ms(old, "steady_ms") is None
    assert sweep.timer_ms(old, "steady_short_ms") == 0.0125
    assert sweep.timer_ms(fallback, "steady_ms") is None
    assert sweep.timer_ms(fallback, "steady_short_ms") == 0.0115
    assert sweep.timer_ms(old, "event_ms") is None
    assert sweep._ratio(new, new) == (1.0, "steady_ms")
    assert sweep._ratio(old, new) == (0.0125 / 0.011, "steady_short_ms")
    assert sweep._ratio(new, old) == (0.011 / 0.0125, "steady_short_ms")
    assert sweep._ratio(fallback, old) == (0.0115 / 0.0125, "steady_short_ms")
    # (a named timer one side lacks gives no ratio; nor does a wrong result)
    assert sweep._ratio(old, new, "steady_ms") == (None, None)
    assert sweep._ratio({**new, "status": "wrong"}, new) == (None, None)
    # A window whose samples were all zero or negative reads infinity: no
    # reading, so the ratio takes the next timer both records have.
    unresolved = {**new, "steady_ms": float("inf")}
    assert sweep.timer_ms(unresolved, "steady_ms") is None
    assert sweep._ratio(unresolved, new) == (1.0, "steady_short_ms")
    assert sweep.timer_ms({**new, "steady_ms": float("nan")}, "steady_ms") is None
    assert sweep.timer_ms({**new, "bench_ms": -1.0}, "bench_ms") is None
    # ``abab`` pairs its rounds the same way: a round with such a window on
    # either side is no round of the medians and the ratios.
    inf = float("inf")
    assert sweep.paired_medians([[1.0, 2.0], [inf, 2.0], [1.0, 3.0], [2.0, 0.0]]) == (
        1.0,
        2.5,
        2.5,
        [2.0, 3.0],
    )
    assert sweep.paired_medians([[inf, 2.0], [1.0, inf]]) == (None, None, None, [])


def _standard_json(text):
    """``text`` as a standard parser reads it. Python's own accepts the
    ``Infinity`` and ``NaN`` that ``json.dumps`` writes for a float JSON has
    no token for."""

    def refuse(token):
        raise AssertionError(f"{token} is not JSON")

    return json.loads(text, parse_constant=refuse)


def test_a_float_json_cannot_hold_is_written_as_null() -> None:
    inf, nan = float("inf"), float("nan")
    record = {
        "status": "ok",
        "steady_ms": inf,
        "steady_runs_ms": [0.010, inf, 0.012],
        "steady_calls": [103, 103, 103],
        "rounds": [(0.010, 0.020), (inf, 0.020), (0.011, nan), (-inf, 0.020)],
        "max_abs_err": inf,
        "pinned_from": Path("pins/record.json"),
    }
    written = _standard_json(sweep.json_text(record, indent=2))
    # (in its place: a list of runs or rounds keeps its positions)
    assert written == {
        "status": "ok",
        "steady_ms": None,
        "steady_runs_ms": [0.010, None, 0.012],
        "steady_calls": [103, 103, 103],
        "rounds": [[0.010, 0.020], [None, 0.020], [0.011, None], [None, 0.020]],
        "max_abs_err": None,
        "pinned_from": "pins/record.json",
    }
    # The sweep reads a null as it reads the infinity: no reading.
    assert sweep.timer_ms(written, "steady_ms") is None
    assert sweep.paired_medians(written["rounds"]) == (0.010, 0.020, 2.0, [2.0])


def _on_cpu(monkeypatch, result, reference):
    """``worker`` and ``abab`` without a GPU: the cell's functions (returned:
    Helion's and torch's) give ``result`` and the reference ``reference``."""

    def helion_fn():
        return result

    def torch_fn():
        return result

    built = sweep.Built(helion_fn, torch_fn, lambda: reference, [], "fake", {})
    monkeypatch.setattr(sweep, "build", lambda cell, provider: built)
    monkeypatch.setattr(sweep, "gpu_info", lambda: {"name": "none"})
    monkeypatch.setattr(sweep, "_git_commit", lambda: "none")
    monkeypatch.setattr(sweep.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(sweep.torch.cuda, "synchronize", lambda: None)
    return helion_fn, torch_fn


def test_a_worker_writes_an_unresolved_window_as_json(monkeypatch, tmp_path, capsys):
    """The record and the ``RESULT`` line of a worker whose burst and
    long-batch windows could not be resolved (they read infinity)."""
    cell = sweep.all_cells()[0]
    inf = float("inf")
    _on_cpu(monkeypatch, sweep.torch.ones(2, 2), sweep.torch.ones(2, 2))
    timings = {
        "event_ms": 0.012,
        "event_runs_ms": [0.012],
        "bench_ms": inf,
        "bench_runs_ms": [inf],
        "steady_ms": inf,
        "steady_runs_ms": [inf],
        "steady_calls": [103],
        "steady_short_ms": 0.010,
        "steady_short_runs_ms": [0.010],
    }
    monkeypatch.setattr(sweep, "time_fn", lambda fn, reps: dict(timings))
    path = tmp_path / "record.json"
    args = SimpleNamespace(
        cell=cell.id,
        provider="torch",
        effort="none",
        seed=None,
        reps=1,
        pin_from=None,
        json=path,
    )
    with patch.dict("os.environ"):  # (a worker sets its backend there)
        sweep.worker(args)
    record = _standard_json(path.read_text())
    assert record["status"] == "ok"
    assert {key: record[key] for key in timings} == {
        **timings,
        "bench_ms": None,
        "bench_runs_ms": [None],
        "steady_ms": None,
        "steady_runs_ms": [None],
    }
    # (the first timer with a reading gives the throughput)
    assert record["tflops"] == cell.flops / 0.010 / 1e9
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith(f"RESULT {cell.id} torch ")
    result = _standard_json(line.removeprefix(f"RESULT {cell.id} torch "))
    assert (result["steady_ms"], result["bench_ms"]) == (None, None)
    assert (result["event_ms"], result["tflops"]) == (0.012, record["tflops"])


def test_abab_writes_unresolved_windows_as_json(monkeypatch, tmp_path):
    """Rounds with a window that read infinity keep their places in the
    record, as nulls; so does the error of a result with no finite element."""
    cell = sweep.all_cells()[0]
    inf = float("inf")
    cute_fn, torch_fn = _on_cpu(
        monkeypatch, sweep.torch.full((2, 2), float("nan")), sweep.torch.ones(2, 2)
    )
    monkeypatch.setattr(sweep, "pin_from_record", lambda kernels, record: 1)
    monkeypatch.setattr(sweep, "steady_thermal_warmup", lambda fns: None)
    burst = iter([[0.010, 0.020], [inf, 0.020]])
    monkeypatch.setattr(
        "helion.autotuner.benchmarking.interleaved_bench",
        lambda fns, **kwargs: next(burst),
    )
    long = {
        cute_fn: iter([(0.010, 103), (inf, 103)]),
        torch_fn: iter([(0.020, 52), (0.021, 52)]),
    }
    short = {cute_fn: iter([0.011, 0.012]), torch_fn: iter([inf, 0.024])}
    monkeypatch.setattr(sweep, "steady_window", lambda fn: next(long[fn]))
    monkeypatch.setattr(sweep, "steady_short_window_ms", lambda fn: next(short[fn]))
    pin = tmp_path / "pin.json"
    pin.write_text("{}")
    path = tmp_path / "abab.json"
    args = SimpleNamespace(cell=cell.id, pin_from=pin, rounds=2, json=path)
    with patch.dict("os.environ"):  # (``abab`` sets its backend there)
        sweep.abab(args)
    record = _standard_json(path.read_text())
    assert record["rounds"] == [[0.010, 0.020], [None, 0.020]]
    assert record["steady_rounds"] == [[0.010, 0.020], [None, 0.021]]
    assert record["steady_calls"] == [[103, 52], [103, 52]]
    assert record["steady_short_rounds"] == [[0.011, None], [0.012, 0.024]]
    # (the ratios are those of the rounds with a reading on both sides)
    assert (record["ratio"], record["steady_ratio"]) == (2.0, 2.0)
    assert record["steady_short_ratio"] == 2.0
    assert (record["correct"], record["max_abs_err"]) == (False, None)


def test_a_summary_of_an_earlier_sweeps_records_is_json(tmp_path):
    """A record written before ``json_text`` holds ``Infinity``: it is read
    as no reading, and the summary does not pass it on."""
    cell = sweep.all_cells()[0]
    out = tmp_path / "out"
    out.mkdir()
    cute = {"cell": cell.id, "provider": "cute", "status": "ok"}
    cute.update(steady_ms=float("inf"), bench_ms=0.010, max_abs_err=float("inf"))
    torch = {"cell": cell.id, "provider": "torch", "status": "ok"}
    torch.update(steady_ms=0.021, bench_ms=0.020)
    sweep.record_path(out, cell, "cute").write_text(json.dumps(cute))
    sweep.record_path(out, cell, "torch").write_text(json.dumps(torch))
    assert "Infinity" in sweep.record_path(out, cell, "cute").read_text()
    sweep.summarize(
        SimpleNamespace(
            out=str(out), baseline_out=None, cells=f"^{re.escape(cell.id)}$", timer=None
        )
    )
    summary = _standard_json((out / "summary.json").read_text())
    (row,) = summary["rows"]
    assert (row["ratio"], row["ratio_timer"]) == (2.0, "bench_ms")
    assert (row["cute_ms"], row["cute_max_abs_err"]) == (0.010, None)
    assert summary["geomean"] == 2.0
