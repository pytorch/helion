"""Local projection, authenticated intake and replay without CUDA or GitHub."""

from __future__ import annotations

import datetime as dt
import importlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

from pretuned_kernels.sm120 import __main__ as suite
import pytest

pytestmark = pytest.mark.cpu_only
DASHBOARD = Path(__file__).resolve().parents[1] / ".github/dashboard"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(DASHBOARD))
    return tuple(
        importlib.import_module(name)
        for name in (
            "rtx5090_input",
            "nightly_source",
            "publish_nightly",
            "build_pretuned_dashboard_data",
        )
    )


@pytest.fixture
def run(tmp_path, modules):
    feed = modules[0]
    configs = {case.name: case.config for case in suite.cases(False)}
    assert feed.source_sha(suite.protocol(), configs) == feed.SOURCE_SHA, (
        "Review SM120 suite and preset changes before updating the intake digest"
    )
    env = {"protocol": suite.protocol(), "device": feed.DEVICE, "capability": "12.0"}
    rows = [
        {
            "name": case.name,
            "config": case.config,
            "reference": "flash_varlen"
            if isinstance(case, suite.Attention)
            else "bf16_linear",
            "reference_us": 12.5,
            "helion_us": 10.0,
            "speedup": 1.25,
            "relative_l2": 0.001,
            "max_abs": 0.01,
        }
        for case in suite.cases(False)
    ]
    report = {
        "schema_version": 1,
        "environment": env,
        "quick": False,
        "results": rows,
        "regressions": [],
        "debug": "DO_NOT_UPLOAD",
    }
    path = tmp_path / "bench/results/report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))
    meta = {
        "sha": "a" * 40,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_supplied": True,
        "jobs": {"bench": 0, "cute": 0, "triton": 0},
    }
    (tmp_path / "run.json").write_text(json.dumps(meta))
    for backend in ("cute", "triton"):
        (tmp_path / backend).mkdir()
        (tmp_path / backend / "run.log").write_text(
            f"DO_NOT_UPLOAD\n{backend}-gpu0  0  -  12s  2 passed, 1 skipped\nVERDICT: PASS\n"
        )
    return tmp_path


def test_projection_and_dispatch(run, modules, monkeypatch):
    feed, _, pub, _ = modules
    wire = feed.project(run)
    assert len(wire) < 2048
    for private in (
        b"DO_NOT_UPLOAD",
        b"helion_us",
        b"config",
        b"relative_l2",
        b"_t192_",
    ):
        assert private not in wire
    path = run / "payload.json"
    path.write_bytes(wire)
    doc, body = pub.prepare(feed, path)
    assert len(doc["speedups"]) == 9
    assert sum(row["wins"] for row in doc["speedups"].values()) == 23
    assert doc["tests"]["cute"] == {"passed": 2, "failed": 0, "skipped": 1}
    assert json.loads(body) == {"ref": "main", "inputs": {"report": wire.decode()}}
    with patch.object(pub, "HTTPSConnection") as client:
        monkeypatch.setattr(sys, "argv", ["publish_rtx5090", str(path)])
        pub.main(feed)
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--dispatch", "wrong"])
        with pytest.raises(ValueError, match="not confirmed"):
            pub.main(feed)
        client.assert_not_called()
        monkeypatch.setenv("RTX5090_DASHBOARD_TOKEN", "mock")
        client.return_value.getresponse.return_value.status = 204
        pub.dispatch(feed, body)
        assert client.return_value.request.call_args.args == (
            "POST",
            "/repos/pytorch/helion/actions/workflows/benchmark_rtx5090_ingest.yml/dispatches",
        )


def test_review_pin_covers_bf16_presets(run, modules, monkeypatch):
    # Even when worker and projector agree on new presets, publication needs
    # an explicit pin update. The local timing protocol alone is unchanged.
    path = run / "bench/results/report.json"
    report = json.loads(path.read_text())
    preset = suite.Attention(192, 6000, sliding=True).config
    monkeypatch.setitem(
        preset, "cute_bf16_kv_attn_bn", preset["cute_bf16_kv_attn_bn"] + 16
    )
    configs = {case.name: case.config for case in suite.cases(False)}
    for row in report["results"]:
        row["config"] = configs[row["name"]]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="source digest"):
        modules[0].project(run)


def test_calibrations_cannot_replace_gated_nightlies(run, modules):
    path = run / "run.json"
    meta = json.loads(path.read_text())
    del meta["baseline_supplied"]
    for record in (meta, dict(meta, baseline_supplied=False)):
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="requires --baseline"):
            modules[0].project(run)


def test_reject_invalid_runs(run, modules):
    feed = modules[0]
    path = run / "bench/results/report.json"
    report = json.loads(path.read_text())
    rows = report["results"]
    for invalid in (
        dict(report, quick=True),
        dict(report, results=rows[:-1]),
        dict(report, results=[rows[0], *rows[:-1]]),
        dict(report, results=[dict(rows[0], speedup=1.8), *rows[1:]]),
        dict(report, results=[dict(rows[0], relative_l2=0.5), *rows[1:]]),
        dict(report, environment=dict(report["environment"], protocol="0" * 64)),
        dict(report, regressions=["inconsistent"]),
    ):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            feed.project(run)
    path.write_text(json.dumps(report))
    for line in ("0 passed, 29 skipped", "crashed", "1 passed, 1 failed"):
        (run / "cute/run.log").write_text(
            f"cute-gpu0  0  -  1s  {line}\nVERDICT: PASS\n"
        )
        with pytest.raises(ValueError):
            feed.project(run)
    (run / "run.json").write_text('{"jobs":{"bench":0},"baseline_supplied":true}')
    with pytest.raises(ValueError):
        feed.project(run)


def test_closed_wire_contract(run, modules):
    feed = modules[0]
    wire = feed.project(run)
    doc = json.loads(wire)
    date = doc["date"]
    sha = doc["helion_sha"]
    for invalid in (
        dict(doc, hostname="private"),
        dict(doc, unit_tests_passed=172),
        dict(doc, schema=4),
        dict(doc, schema=True),
        dict(doc, speedups={}),
        dict(doc, tests={}),
        dict(doc, source_sha="0" * 64),
        dict(doc, date="2000-01-01T00:00:00Z"),
        dict(
            doc,
            tests=dict(doc["tests"], cute={"passed": True, "failed": 0, "skipped": 0}),
        ),
        dict(
            doc,
            tests=dict(doc["tests"], triton={"passed": 1, "failed": -1, "skipped": 0}),
        ),
    ):
        with pytest.raises(ValueError):
            feed.receive_speedups(json.dumps(invalid).encode(), sha, date)
    with pytest.raises(ValueError, match="main SHA"):
        feed.receive_speedups(wire, "b" * 40, date)
    with pytest.raises(ValueError, match="duplicate"):
        feed.receive_speedups(b'{"schema":1,' + wire[1:], sha, date)


def test_failed_tests_and_slowdown_are_independent(run, modules):
    feed, source, _, builder = modules
    before = json.loads(feed.project(run))
    before["date"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    path = run / "bench/results/report.json"
    path.write_text(
        json.dumps(dict(json.loads(path.read_text()), regressions=["private details"]))
    )
    meta = json.loads((run / "run.json").read_text())
    meta["jobs"].update(bench=1, triton=1)
    (run / "run.json").write_text(json.dumps(meta))
    (run / "triton/run.log").write_text(
        "triton-gpu0 0 - 1s 1 passed, 1 failed\nVERDICT: FAIL (1 failing)\n"
    )
    wire = feed.project(run)
    assert b"private details" not in wire
    after = json.loads(wire)
    ready = []
    source.extend(
        feed, ready, {}, str(run), [("51", before), ("53", after), ("52", after)]
    )
    data = builder.build_dashboard_data(run, ready, {}, {"rtx5090", "m5"})
    assert [r["run_id"] for r in data["runs"]] == ["51", "53"]
    assert data["runs"][-1]["measurement_status"] == "regression"
    assert data["runs"][-1]["tests"]["triton"]["failed"] == 1
    assert data["stats"]["failed_count"] == 0
    assert not builder.parse_run(run / "53")
    assert not builder.parse_run(run / "53", external="m5")
    assert len(builder.parse_run(run / "53", local=True)) == 9
    ready = []
    source.extend(feed, ready, data, str(run), [])
    assert builder.build_dashboard_data(run, ready, data)["summary"] == data["summary"]


def test_verified_intake_through_docs_build(run, modules, monkeypatch):
    feed, source, _, builder = modules
    wire = feed.project(run)
    doc = json.loads(wire)
    repo = "pytorch/helion"
    meta = {
        "id": 577,
        "head_repository": {"full_name": repo},
        "head_branch": "main",
        "actor": {"id": 42},
        "event": "workflow_dispatch",
        "head_sha": doc["helion_sha"],
        "run_attempt": 1,
        "path": ".github/workflows/benchmark_rtx5090_ingest.yml",
        "created_at": doc["date"],
        "conclusion": "success",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("rtx5090.json", wire)
    assert not source.trusted(feed, meta, repo, "41")
    assert not source.trusted(
        feed, dict(meta, path=".github/workflows/benchmark_m5_ingest.yml"), repo, "42"
    )
    assert not list(source.discover(feed, repo, "", {}, pytest.fail))

    def api(endpoint):
        if "/workflows/benchmark_rtx5090_ingest.yml/" in endpoint:
            return {"workflow_runs": [dict(meta, id=444, head_branch="feature"), meta]}
        assert "/577/artifacts?" in endpoint
        return {
            "artifacts": [
                {
                    "id": 77,
                    "name": "rtx5090-nightly-v1",
                    "expired": False,
                    "size_in_bytes": len(buf.getvalue()),
                }
            ]
        }

    monkeypatch.chdir(run)
    monkeypatch.delenv("M5_PUBLISHER_ID", raising=False)
    monkeypatch.setenv("RTX5090_PUBLISHER_ID", "42")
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
    data = json.loads((run / "pretuned-dashboard-data.json").read_text())
    assert data["platform_shorts"] == ["rtx5090"]
    assert data["latest_run"]["tests"] == doc["tests"]
    assert len(data["summary"]) == 9
    assert all(len(row["history"]) == 1 and row["cudagraph"] for row in data["summary"])
    assert set(data["summary"][0]["baselines"]) == {"flash_varlen"}
