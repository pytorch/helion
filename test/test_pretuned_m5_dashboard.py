"""No network, Metal runtime or historical site data needed for these checks."""

from __future__ import annotations

import datetime as dt
import importlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

from pretuned_kernels.m5 import bench
from pretuned_kernels.m5.__main__ import kernel_source_sha
from pretuned_kernels.m5.__main__ import protocol
import pytest

pytestmark = [pytest.mark.cpu_only, pytest.mark.m5]

DASHBOARD = Path(__file__).resolve().parents[1] / ".github/dashboard"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(DASHBOARD))
    return tuple(
        importlib.import_module(name)
        for name in (
            "m5_input",
            "nightly_source",
            "build_pretuned_dashboard_data",
            "publish_nightly",
        )
    )


def _report(m, days=0):
    date = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    return {
        "schema": 2,
        "device": "Apple M5 Max",
        "date": date.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_sha": kernel_source_sha(),
        "protocol": protocol(),
        "helion_sha": "a" * 40,
        "status": "pass",
        "edge_checks": {"minimum_ring": 12, "centered_int8": 6},
        "errors": [],
        "local_debug": "NEVER_PUBLISH",
        "stability": {"helion_noise": 0, "reference_noise": 0, "reference_drift": 0},
        "rows": [
            {
                "kernel": k,
                "case": f"NEVER_PUBLISH_{i}",
                "baseline": ref,
                "helion_us": 10.0,
                "base_us": 20.0 if days else 12.5,
                "rel_error": 0.002,
                "checks": 3,
                "copies": 4,
                "samples_us": [10.0] * 7,
                "base_samples_us": [20.0 if days else 12.5] * 7,
                "verdict": "pass",
            }
            for k, (count, ref, _) in m.EXPECTED.items()
            for i in range(count)
        ],
    }


def test_only_complete_aggregate_can_leave_the_host(modules, tmp_path):
    m, _, _, publisher = modules
    assert {k: v[0] for k, v in m.EXPECTED.items()} == bench.EXPECTED
    assert kernel_source_sha() == m.KERNEL_SHA
    assert protocol() == m.PROTOCOL, (
        "Review the M5 workload and update PROTOCOL in .github/dashboard/m5_input.py; "
        "this invalidates old baselines"
    )
    r = _report(m)
    raw = tmp_path / "report.json"
    raw.write_bytes(m.encode(r))
    wire = m.project(raw)
    assert len(wire) <= 2048
    for word in (
        b"NEVER_PUBLISH",
        b"case",
        b"helion_us",
        b"base_us",
        b"rel_error",
        b"rows",
    ):
        assert word not in wire
    d = m.receive_speedups(wire, r["helion_sha"], r["date"])
    assert set(d["speedups"]) == set(m.EXPECTED)
    assert d["speedups"]["linear_o"] == {
        "geomean": 1.25,
        "best_speedup": 1.25,
        "wins": 12,
    }
    assert b"protocol" not in wire and b"stability" not in wire
    for invalid in [
        dict(r, stability={}),
        dict(r, stability=dict(r["stability"], reference_drift=0.5)),
        dict(r, protocol="0" * 64),
        dict(r, source_sha="0" * 64),
        dict(r, status="error"),
        dict(r, errors=["failed"]),
        dict(r, edge_checks={}),
        dict(r, rows=r["rows"][:-1]),
        dict(r, rows=[*r["rows"][:-1], r["rows"][0]]),
        dict(r, rows=[dict(r["rows"][0], rel_error=0.5), *r["rows"][1:]]),
        dict(r, rows=[dict(r["rows"][0], checks=0), *r["rows"][1:]]),
        dict(r, rows=[dict(r["rows"][0], base_us=1000), *r["rows"][1:]]),
        dict(r, rows=[dict(r["rows"][0], samples_us=[]), *r["rows"][1:]]),
    ]:
        raw.write_bytes(m.encode(invalid))
        with pytest.raises(ValueError):
            m.project(raw)
    with pytest.raises(ValueError):
        m.receive_speedups(wire, "f" * 40, r["date"])
    for bad in (
        dict(d, extra="NEVER_PUBLISH"),
        dict(d, source_sha="0" * 64),
        dict(d, speedups={}),
        dict(
            d,
            speedups={
                **d["speedups"],
                "linear_o": dict(d["speedups"]["linear_o"], geomean=1.234567),
            },
        ),
    ):
        with pytest.raises(ValueError):
            m.receive_speedups(m.encode(bad), r["helion_sha"], r["date"])


def test_m5_test_count_is_optional_and_strict(modules, tmp_path):
    m, _, _, publisher = modules
    report = _report(m)
    path = tmp_path / "payload.json"
    legacy = m.speedups(report)
    assert legacy["schema"] == 3 and "unit_tests_passed" not in legacy
    path.write_bytes(m.encode(legacy))
    assert publisher.prepare(m, path)[0] == legacy
    report["unit_tests_passed"] = 172
    report["unit_tests_log"] = "NEVER_PUBLISH"
    # Performance regressions are independent of a successful test gate.
    report["status"] = report["rows"][0]["verdict"] = "regression"
    wire = m.speedups(report)
    assert wire == dict(legacy, schema=4, status="regression", unit_tests_passed=172)
    path.write_bytes(m.encode(wire))
    clean, body = publisher.prepare(m, path)
    assert clean == wire and b"NEVER_PUBLISH" not in body
    assert json.loads(body)["inputs"]["report"] == path.read_text()
    for value in [None, False, True, 0, -1, 10_000_000, 2.5, "123", {"log": "text"}]:
        with pytest.raises(ValueError, match="test count"):
            m.speedups(dict(report, unit_tests_passed=value))
    for bad in [dict(legacy, schema=4), dict(wire, schema=3), dict(wire, log="text")]:
        with pytest.raises(ValueError):
            m.receive_speedups(m.encode(bad), wire["helion_sha"], wire["date"])


def test_recovered_projects_only_the_matching_validated_pair(modules):
    m, _, _, _ = modules
    report = _report(m)
    row = report["rows"][0]
    repeat = dict(row, base_us=40, base_samples_us=[40] * 7)
    row.update(verdict="recovered", helion_us=30, samples_us=[30] * 7, repeat=repeat)
    result = m.speedups(report)["speedups"][row["kernel"]]
    assert result["best_speedup"] == 4.0
    assert result["wins"] == m.EXPECTED[row["kernel"]][0]
    for bad in (None, dict(repeat, case="other"), dict(repeat, checks=0)):
        row["repeat"] = bad
        with pytest.raises(ValueError):
            m.speedups(report)


def test_publisher_default_and_destination(modules, tmp_path, monkeypatch):
    m, _, _, publisher = modules
    doc = m.speedups(_report(m))
    path = tmp_path / "payload.json"
    path.write_bytes(m.encode(doc))
    monkeypatch.setattr(sys, "argv", ["publish_nightly", str(path)])
    with patch.object(publisher, "HTTPSConnection") as client:
        publisher.main(m)
        monkeypatch.setattr(
            sys, "argv", ["publish_nightly", str(path), "--dispatch", "wrong"]
        )
        with pytest.raises(ValueError):
            publisher.main(m)
        client.assert_not_called()
        monkeypatch.setenv("M5_DASHBOARD_TOKEN", "mock")
        client.return_value.getresponse.return_value.status = 307
        _, body = publisher.prepare(m, path)
        with pytest.raises(RuntimeError, match="HTTP 307"):
            publisher.dispatch(m, body)
        client.assert_called_once_with("api.github.com", timeout=45)
        send = client.return_value.request
        send.assert_called_once()
        assert send.call_args.args == (
            "POST",
            "/repos/pytorch/helion/actions/workflows/benchmark_m5_ingest.yml/dispatches",
        )
        assert json.loads(send.call_args.kwargs["body"]) == {
            "ref": "main",
            "inputs": {"report": path.read_text()},
        }


def test_independent_nightlies_and_history(modules, tmp_path):
    m, source, builder, _ = modules
    first = m.speedups(_report(m, 1))
    second = m.speedups(dict(_report(m), unit_tests_passed=172))
    ready = []
    source.extend(
        m, ready, {}, str(tmp_path), [("101", first), ("102", second), ("102", second)]
    )
    data = builder.build_dashboard_data(str(tmp_path), ready, {}, {"m5", "h100"})
    assert len(data["runs"]) == 2
    assert all(
        r["reported_platforms"] == r["expected_platforms"] == ["m5"]
        for r in data["runs"]
    )
    assert len(data["summary"]) == 8
    for row in data["summary"]:
        assert row["geomean_delta_pct"] == -37.5
        assert row["status"] == "regressed"
    assert not builder.parse_run(str(tmp_path / "102"))
    ready = []
    source.extend(m, ready, data, str(tmp_path), [])
    cached = builder.build_dashboard_data(str(tmp_path), ready, data, {"m5", "h100"})
    assert cached["summary"] == data["summary"]
    assert "unit_tests_passed" not in cached["runs"][0]
    assert cached["runs"][1]["unit_tests_passed"] == 172


def test_docs_ingest_with_mock_actions(modules, tmp_path, monkeypatch):
    m, source, builder, _ = modules
    repo = "pytorch/helion"
    doc = m.speedups(dict(_report(m), unit_tests_passed=172))
    meta = {
        "id": 501,
        "actor": {"id": 42},
        "event": "workflow_dispatch",
        "path": ".github/workflows/benchmark_m5_ingest.yml",
        "head_repository": {"full_name": repo},
        "head_branch": "main",
        "head_sha": doc["helion_sha"],
        "conclusion": "success",
        "created_at": doc["date"],
        "run_attempt": 1,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("m5.json", m.encode(doc))

    def api(endpoint):
        if "/workflows/benchmark_m5_ingest.yml/runs" in endpoint:
            return {"workflow_runs": [meta, dict(meta, id=999, head_branch="feature")]}
        assert "/501/artifacts?" in endpoint
        return {
            "artifacts": [
                {
                    "name": m.SOURCE,
                    "id": 96,
                    "expired": False,
                    "size_in_bytes": len(buf.getvalue()),
                }
            ]
        }

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RTX5090_PUBLISHER_ID", raising=False)
    monkeypatch.setenv("M5_PUBLISHER_ID", "42")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "builder",
            "--repo",
            repo,
            "--dispatch-workflow",
            str(DASHBOARD.parent / "workflows/benchmark_pretuned_dispatch.yml"),
        ],
    )
    monkeypatch.setattr(builder, "fetch_runs", lambda *args: [])
    monkeypatch.setattr(builder, "gh_api", api)
    with patch.object(source.subprocess, "run") as cli:
        cli.return_value.stdout = buf.getvalue()
        builder.main()
        cli.assert_called_once()
        assert cli.call_args.args[0] == [
            "gh",
            "api",
            f"repos/{repo}/actions/artifacts/96/zip",
        ]
    data = json.loads((tmp_path / "pretuned-dashboard-data.json").read_text())
    assert data["platform_shorts"] == ["m5"]
    assert data["runs"][0]["full_sha"] == doc["helion_sha"]
    assert data["runs"][0]["measurement_status"] == "pass"
    assert data["runs"][0]["unit_tests_passed"] == 172
    assert len(data["summary"]) == 8


def test_only_trusted_main_intake(modules):
    m, source, _, _ = modules
    repo = "pytorch/helion"
    run = {
        "id": 1,
        "head_repository": {"full_name": repo},
        "head_branch": "main",
        "actor": {"id": 42},
        "event": "workflow_dispatch",
        "run_attempt": 1,
        "path": ".github/workflows/benchmark_m5_ingest.yml",
        "conclusion": "success",
    }
    assert source.trusted(m, run, repo, "42")
    for change in [
        {"head_branch": "test"},
        {"run_attempt": 2},
        {"actor": {"id": 43}},
        {"event": "pull_request"},
        {"path": "other.yml"},
        {"head_repository": {"full_name": "fork/helion"}},
    ]:
        assert not source.trusted(m, {**run, **change}, repo, "42")
    assert not list(source.discover(m, repo, "", {}, pytest.fail))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("m5.json", b"{}")
        archive.writestr("other.json", b"{}")
    with pytest.raises(ValueError):
        source.unpack(m, buf.getvalue())
