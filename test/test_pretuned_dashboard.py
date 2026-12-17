"""Tests for the pretuned benchmark dashboard data builder."""

from __future__ import annotations

import datetime
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import urllib.error
import zipfile

import pytest

pytestmark = pytest.mark.cpu_only

_BUILDER_PATH = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "dashboard"
    / "build_pretuned_dashboard_data.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_pretuned_dashboard_builder", _BUILDER_PATH
)
assert _SPEC is not None
assert _SPEC.loader is not None
_BUILDER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BUILDER)


def _run(run_id: str, date: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "sha": f"sha{run_id}",
        "full_sha": f"full-sha-{run_id}",
        "date": date,
        "branch": "main",
        "is_nightly": True,
    }


def _write_artifact(
    cache_dir: Path, run_id: str, records: list[dict], platform: str = "h100"
) -> None:
    artifact_dir = cache_dir / run_id / f"pretuned-results-{platform}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "pretuned-bench.json").write_text(json.dumps(records))


def test_latest_kernel_failure_replaces_previous_speedup(tmp_path: Path) -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    first_run = _run("1", (now - datetime.timedelta(days=1)).isoformat())
    second_run = _run("2", now.isoformat())
    runs = [first_run, second_run]
    common = {
        "device": "NVIDIA H100",
        "compute_capability": "sm90",
        "cudagraph": False,
    }
    _write_artifact(
        tmp_path / "first-build",
        "1",
        [
            {
                **common,
                "kernel": "failed_kernel",
                "geomean": 2.0,
                "helion_wins": 4,
                "total": 4,
                "best_speedup": 2.5,
            },
            {
                **common,
                "kernel": "healthy_kernel",
                "geomean": 1.5,
                "helion_wins": 3,
                "total": 4,
                "best_speedup": 2.0,
            },
        ],
    )
    existing = _BUILDER.build_dashboard_data(tmp_path / "first-build", [first_run])

    _write_artifact(
        tmp_path / "incremental-build",
        "2",
        [
            {
                **common,
                "kernel": "failed_kernel",
                "error": "RuntimeError: compile failed",
            },
            {
                **common,
                "kernel": "healthy_kernel",
                "geomean": 3.0,
                "helion_wins": 4,
                "total": 4,
                "best_speedup": 3.5,
            },
            {
                **common,
                "kernel": "unsupported_kernel",
                "skipped": "pretuned for ['b200']; current hardware is h100",
            },
        ],
    )

    data = _BUILDER.build_dashboard_data(
        tmp_path / "incremental-build", runs, existing_data=existing
    )
    summary = {entry["kernel"]: entry for entry in data["summary"]}

    failed = summary["failed_kernel"]
    assert failed["failed"] is True
    assert failed["status"] == "failed"
    assert failed["error"] == "RuntimeError: compile failed"
    assert failed["geomean"] == 0
    assert failed["geomean_delta_pct"] is None
    assert failed["history"][-1]["error"] == "RuntimeError: compile failed"

    assert "unsupported_kernel" not in summary
    assert data["stats"]["failed_count"] == 1
    assert data["stats"]["unchanged_count"] == 0
    assert data["stats"]["geomean"] == 3.0


def test_nonfinite_baseline_does_not_poison_the_dashboard(tmp_path: Path) -> None:
    """A bad per-baseline value becomes a kernel error for fresh and cached reports."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run = _run("1", now)
    healthy = {"kernel": "ok", "geomean": 1.2, "total": 1}
    bad = dict(
        healthy, kernel="bad", baselines={"eager": {"best_speedup": float("nan")}}
    )
    _write_artifact(tmp_path, "1", [healthy, bad])
    data = _BUILDER.build_dashboard_data(tmp_path, [run])
    json.dumps(data, allow_nan=False)
    by_name = {k["kernel"]: k for k in data["summary"]}
    assert by_name["ok"]["geomean"] == 1.2
    assert by_name["bad"]["failed"]
    old = by_name["ok"]["history"][0]
    old["baselines"] = {"eager": {"best_speedup": float("inf")}}
    rebuilt = _BUILDER.build_dashboard_data(
        tmp_path / "empty", [run], existing_data=data
    )
    json.dumps(rebuilt, allow_nan=False)
    assert all(k["failed"] for k in rebuilt["summary"])


@pytest.mark.parametrize("conclusion", ["timed_out", "startup_failure"])
def test_failed_platform_without_an_artifact_keeps_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conclusion: str
) -> None:
    when = datetime.datetime.now(datetime.timezone.utc).isoformat()
    records = [
        ("run-b200 / benchmark", 2, "success"),
        ("run-h100 / benchmark", 2, "failure"),
        ("run-h100 / benchmark", 1, "failure"),
        ("run-b200 / benchmark", 1, "failure"),
        ("run-gb300", 2, "skipped"),
        ("trigger-docs-deploy", 2, "failure"),
    ]
    run = {
        "id": 5,
        "head_sha": "a" * 40,
        "created_at": when,
        "conclusion": conclusion,
        "event": "schedule",
        "run_attempt": 2,
    }
    workflows = {"workflows": [{"name": "Pretuned", "id": 7}]}
    listed = {"workflow_runs": [run]}
    end = {"workflow_runs": []}
    jobs = {
        "jobs": [
            {
                "name": name,
                "run_attempt": attempt,
                "conclusion": status,
                "started_at": when if name.startswith("run-h100") else None,
            }
            for name, attempt, status in records
        ]
    }
    responses = iter((workflows, listed, jobs, end, workflows, listed, end))
    monkeypatch.setattr(_BUILDER, "gh_api", lambda endpoint: next(responses))
    runs = _BUILDER.fetch_runs("pytorch/helion", "Pretuned", 2)
    assert runs[0]["failed_platforms"] == ["h100"]
    assert runs[0]["platform_attempts"] == {"h100": 1, "b200": 2}
    assert _BUILDER.fetch_runs("pytorch/helion", "Pretuned", 2, {"5": runs[0]}) == runs
    result = _BUILDER.build_dashboard_data(tmp_path, runs)
    assert result["runs"][0]["failed_platforms"] == ["h100"]
    assert result["summary"] == []
    assert result["platform_shorts"] == ["h100"]


@pytest.mark.parametrize("conclusion", [None, "failure"])
def test_unavailable_retry_keeps_its_published_attempt(
    monkeypatch: pytest.MonkeyPatch, conclusion: str | None
) -> None:
    when = datetime.datetime.now(datetime.timezone.utc).isoformat()
    previous = _run("1", when)
    run = {
        "id": 1,
        "head_sha": "a" * 40,
        "created_at": when,
        "conclusion": conclusion,
        "run_attempt": 2,
    }
    pages = [{"workflows": [{"name": "Pretuned", "id": 7}]}, {"workflow_runs": [run]}]
    if conclusion is not None:
        pages.append(None)
    replies = iter([*pages, {"workflow_runs": []}])
    monkeypatch.setattr(_BUILDER, "gh_api", lambda endpoint: next(replies))
    assert _BUILDER.fetch_runs("repo", "Pretuned", 2, {"1": previous}) == [
        dict(previous, _reuse_published=True)
    ]


@pytest.mark.parametrize("cold", [False, True])
def test_retry_of_an_older_nightly_refreshes_its_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cold: bool
) -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    first = _run("1", (now - datetime.timedelta(days=1)).isoformat())
    latest = dict(_run("2", now.isoformat()), failed_platforms=["gb300"])
    metric = {
        "kernel": "copy",
        "geomean": 1.0,
        "helion_wins": 0,
        "total": 1,
        "best_speedup": 1.0,
    }
    _write_artifact(tmp_path / "original", "1", [metric])
    _write_artifact(tmp_path / "original", "1", [metric], platform="b200")
    published = (
        {}
        if cold
        else _BUILDER.build_dashboard_data(tmp_path / "original", [first, latest])
    )
    retry = dict(
        first,
        run_attempt=3,
        platform_attempts={"h100": 3, "b200": 1},
        platform_starts={"h100": now.isoformat()},
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build",
            "--repo",
            "pytorch/helion",
            "--existing-url",
            "https://example.org/previous",
        ],
    )
    monkeypatch.setattr(
        _BUILDER.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps(published).encode()),
    )
    monkeypatch.setattr(_BUILDER, "fetch_runs", lambda *args: [retry, latest])
    downloads: list[str] = []
    # A transport error, then a partial artifact list, must both leave the
    # previous attempt publishable until the new input actually arrives.
    replies = iter(
        (None, {"h100"} if cold else set(), {"h100", "b200"} if cold else {"h100"})
    )

    def download(repo: str, run_id: str, destination: str, platform_starts=None):
        downloads.append(run_id)
        if run_id != "1":
            return {}
        result = next(replies)
        if result:
            path = Path(destination)
            for ps in result:
                report = (
                    dict(metric, geomean=2.0, best_speedup=2.0, helion_wins=1)
                    if ps == "h100"
                    else metric
                )
                _write_artifact(path.parent, path.name, [report], platform=ps)
        return None if result is None else dict.fromkeys(result, "read")

    monkeypatch.setattr(_BUILDER, "download_artifacts", download)
    for visit in range(3):
        _BUILDER.main()
        published = json.loads((tmp_path / "pretuned-dashboard-data.json").read_text())
        observed = {
            entry["platform_short"]: entry["geomean"] for entry in published["summary"]
        }
        first_run = next((r for r in published["runs"] if r["run_id"] == "1"), None)
        if cold and visit == 0:
            assert not observed and first_run is None
        elif cold and visit == 1:
            assert observed == {"h100": 2.0}
            assert first_run and first_run["pending_reports"] == ["b200"]
        else:
            expected = 2.0 if visit == 2 else 1.0
            assert observed == {"h100": expected, "b200": 1.0}
            assert first_run and first_run.get("run_attempt", 1) == (
                3 if visit == 2 else 1
            )
            assert not first_run.get("pending_reports")
    assert downloads == ["1", "2"] * 3
    no_results = dict(
        retry,
        run_attempt=4,
        failed_platforms=["h100", "b200"],
        platform_attempts={"h100": 4, "b200": 4},
    )
    empty = _BUILDER.build_dashboard_data(
        tmp_path / "original", [no_results], published
    )
    assert empty["summary"] == []
    assert empty["platform_shorts"] == ["b200", "h100"]


def test_download_reports_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = [
        {"id": 3, "name": "pretuned-results-h100", "created_at": "2026-12-13"},
        {"id": 2, "name": "pretuned-results-b200", "created_at": "2026-12-13"},
        {"id": 1, "name": "pretuned-results-gb300", "expired": True},
    ]
    monkeypatch.setattr(_BUILDER, "_github_items", lambda *args: artifacts)

    def download(args, stdout, stderr):
        if args[-1].endswith("/3/zip"):
            with zipfile.ZipFile(stdout, "w") as archive:
                archive.writestr(
                    "pretuned-bench.json", '[{"kernel":"copy","geomean":2}]'
                )
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(_BUILDER.subprocess, "run", download)
    result = _BUILDER.download_artifacts("repo", "1", tmp_path)
    assert result == {"h100": "read", "b200": "unavailable", "gb300": "expired"}
    assert _BUILDER.parse_run(tmp_path)[0]["geomean"] == 2


def test_failed_job_retries_its_listed_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    run = dict(
        _run("1", (now - datetime.timedelta(days=1)).isoformat()),
        run_attempt=2,
        failed_platforms=["h100"],
        platform_attempts={"h100": 2},
    )
    later = dict(_run("2", now.isoformat()), failed_platforms=["b200"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build", "--repo", "repo", "--existing-url", "https://example.org/data"],
    )
    data = {}
    monkeypatch.setattr(
        _BUILDER.urllib.request,
        "urlopen",
        lambda *a, **kw: io.BytesIO(json.dumps(data).encode()),
    )
    monkeypatch.setattr(
        _BUILDER, "fetch_runs", lambda *args: [run.copy(), later.copy()]
    )
    outcomes = iter(("unavailable", "read"))

    def download(repo, run_id, destination, starts):
        if run_id != "1":
            return {}
        status = next(outcomes)
        if status == "read":
            dest = Path(destination)
            _write_artifact(dest.parent, dest.name, [{"kernel": "copy", "geomean": 3}])
        return {"h100": status}

    monkeypatch.setattr(_BUILDER, "download_artifacts", download)
    output = tmp_path / "pretuned-dashboard-data.json"
    _BUILDER.main()
    data = json.loads(output.read_text())
    assert data["runs"][0]["pending_reports"] == ["h100"]
    _BUILDER.main()
    data = json.loads(output.read_text())
    assert not data["runs"][0].get("pending_reports")
    assert data["runs"][0]["report_attempts"] == {"h100": 2}
    assert data["summary"][0]["geomean"] == 3


@pytest.mark.parametrize("failed_after_upload", [False, True])
def test_expired_legacy_report_survives_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_after_upload: bool
) -> None:
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    first = _run("8", now)
    _write_artifact(tmp_path, "8", [{"kernel": "copy", "geomean": 2}])
    previous = _BUILDER.build_dashboard_data(tmp_path, [first])
    del previous["runs"][0]["report_attempts"]
    retry = dict(
        first,
        run_attempt=2,
        platform_attempts={"h100": 2, "gb300": 2},
        expired_reports=["h100"],
        failed_platforms=["h100"] if failed_after_upload else [],
    )
    _write_artifact(
        tmp_path, "8-attempt-2", [{"kernel": "copy", "skipped": "unavailable"}], "gb300"
    )
    result = _BUILDER.build_dashboard_data(tmp_path, [retry], previous)
    assert result["platform_shorts"] == ["gb300", "h100"]
    assert result["runs"][0]["report_attempts"] == {"h100": None, "gb300": 2}
    assert result["summary"][0]["history"] == previous["summary"][0]["history"]
    cached = dict(result["runs"][0], _reuse_published=True)
    replay = _BUILDER.build_dashboard_data(tmp_path / "empty", [cached], result)
    assert replay["summary"] == result["summary"]
    assert replay["runs"][0]["report_attempts"] == result["runs"][0]["report_attempts"]

    # Only GB300 reruns. GitHub has removed the older H100 archive listing.
    next_job = dict(
        first,
        run_attempt=3,
        platform_attempts={"h100": 2, "gb300": 3},
        failed_platforms=retry["failed_platforms"],
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build", "--repo", "repo", "--existing-url", "https://example.org/data"],
    )
    monkeypatch.setattr(
        _BUILDER.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps(result).encode()),
    )
    monkeypatch.setattr(_BUILDER, "fetch_runs", lambda *args: [next_job])

    def download(repo, run_id, destination, starts):
        dest = Path(destination)
        _write_artifact(
            dest.parent, dest.name, [{"kernel": "copy", "geomean": 3}], "gb300"
        )
        return {"gb300": "read"}

    monkeypatch.setattr(_BUILDER, "download_artifacts", download)
    _BUILDER.main()
    published = json.loads((tmp_path / "pretuned-dashboard-data.json").read_text())
    assert published["runs"][0]["expired_reports"] == ["h100"]
    assert published["runs"][0]["report_attempts"] == {"h100": None, "gb300": 3}
    assert {row["platform_short"]: row["geomean"] for row in published["summary"]} == {
        "h100": 2,
        "gb300": 3,
    }


def test_outage_preserves_validated_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _write_artifact(tmp_path, "3", [{"kernel": "copy", "geomean": 2}])
    existing = _BUILDER.build_dashboard_data(tmp_path, [_run("3", now)])
    existing["summary"][0]["history"][0]["baselines"] = {
        "eager": {"best_speedup": float("inf")}
    }
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build", "--repo", "repo", "--existing-url", "https://example.org/dashboard"],
    )
    monkeypatch.setattr(_BUILDER, "fetch_runs", lambda *args: [])

    def unavailable(*args, **kwargs):
        raise urllib.error.HTTPError(args[0], 503, "unavailable", None, None)

    monkeypatch.setattr(_BUILDER.urllib.request, "urlopen", unavailable)
    with pytest.raises(urllib.error.HTTPError):
        _BUILDER.main()
    output = tmp_path / "pretuned-dashboard-data.json"
    assert not output.exists()
    monkeypatch.setattr(
        _BUILDER.urllib.request,
        "urlopen",
        lambda *a, **kw: io.BytesIO(json.dumps(existing).encode()),
    )
    _BUILDER.main()
    result = json.loads(output.read_text())
    assert result["summary"][0]["failed"] and result["stats"]["failed_count"] == 1
