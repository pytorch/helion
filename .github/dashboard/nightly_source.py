"""Independent local feeds for build_pretuned_dashboard_data.py (standard library only)."""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING
import zipfile
import zlib

from nightly_input import MAX_WIRE
from nightly_input import check
from nightly_input import encode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

    from nightly_input import Feed

ARCHIVE_LIMIT = 128 * 1024


def trusted(feed: Feed, run: dict, repo: str, actor_id: str) -> bool:
    return (
        repo == "pytorch/helion"
        and run.get("path") == ".github/workflows/" + feed.WORKFLOW
        and run.get("head_branch") == "main"
        and (run.get("head_repository") or {}).get("full_name") == repo
        and run.get("event") == "workflow_dispatch"
        and run.get("conclusion") == "success"
        and run.get("run_attempt") == 1
        and type(run.get("id")) is int
        and run["id"] > 0
        and str((run.get("actor") or {}).get("id")) == actor_id
    )


def unpack(feed: Feed, raw: bytes) -> bytes:
    check(len(raw) <= ARCHIVE_LIMIT, "archive size")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        check(
            archive.namelist() == [f"{feed.ALIAS}.json"], "unexpected archive members"
        )
        info = archive.getinfo(f"{feed.ALIAS}.json")
        check(info.file_size <= MAX_WIRE, "oversized file")
        check(info.compress_type in (0, 8) and not info.flag_bits & 1, "zip format")
        return archive.read(info)


def download(feed: Feed, repo: str, run_id: int, api: Callable) -> bytes:
    data = api(f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100")
    items = [a for a in (data or {}).get("artifacts", []) if a["name"] == feed.SOURCE]
    check(len(items) == 1, "missing or duplicate artifact")
    art = items[0]
    check(
        not art["expired"] and art["size_in_bytes"] <= ARCHIVE_LIMIT, "expired or large"
    )
    endpoint = f"repos/{repo}/actions/artifacts/{int(art['id'])}/zip"
    result = subprocess.run(
        ["gh", "api", endpoint], check=True, capture_output=True, timeout=30
    )
    return unpack(feed, result.stdout)


def discover(
    feed: Feed, repo: str, actor_id: str, existing: dict, api: Callable
) -> Iterator[tuple[str, dict]]:
    """Revalidate successful, immutable dispatches. Never synthesize failed jobs."""
    if repo != "pytorch/helion" or not re.fullmatch(r"[1-9][0-9]*", actor_id):
        return
    published = {r["run_id"] for r in existing.get("runs", [])}
    cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=90)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    page = 1
    while True:
        data = api(
            f"repos/{repo}/actions/workflows/{feed.WORKFLOW}/runs?per_page=100&page={page}"
        )
        if not data or "workflow_runs" not in data:
            print(f"{feed.ALIAS} listing unavailable; retaining published samples")
            return
        runs = data["workflow_runs"]
        for run in runs:
            if run["created_at"] < cutoff:
                return
            if not trusted(feed, run, repo, actor_id) or str(run["id"]) in published:
                continue
            try:
                raw = download(feed, repo, run["id"], api)
                doc = feed.receive_speedups(raw, run["head_sha"], run["created_at"])
            except (
                ValueError,
                TypeError,
                OverflowError,
                KeyError,
                OSError,
                RuntimeError,
                RecursionError,
                EOFError,
                zlib.error,
                zipfile.BadZipFile,
                subprocess.SubprocessError,
            ):
                print(
                    f"{feed.ALIAS} report unavailable or rejected for run {run['id']}"
                )
                continue
            yield str(run["id"]), doc
        if len(runs) < 100:
            return
        page += 1


def extend(
    feed: Feed,
    ready: list,
    existing: dict,
    cache: str,
    reports: Iterable[tuple[str, dict]],
) -> None:
    """One run per device per UTC day. Latest measurement wins, not arrival order."""
    days = {}
    for run in existing.get("runs", []):
        if run.get("source") == feed.SOURCE:
            days[run["date"][:10]] = ({**run, "_reuse_published": True}, None)
    for run_id, doc in reports:
        check(bool(re.fullmatch(r"[1-9][0-9]*", run_id)), "run id")
        date = doc["date"]
        day = date[:10]
        if day in days:
            old = days[day][0]
            if (date, int(run_id)) <= (old["date"], int(old["run_id"])):
                continue
        run = {
            "source": feed.SOURCE,
            "run_id": run_id,
            "run_attempt": 1,
            "platform_attempts": {feed.ALIAS: 1},
            "expected_platforms": [feed.ALIAS],
            "failed_platforms": [],
            "branch": "main",
            "is_nightly": True,
            "date": date,
            "sha": doc["helion_sha"][:8],
            "full_sha": doc["helion_sha"],
            "source_sha": doc["source_sha"],
            "measurement_status": doc["status"],
        }
        if "unit_tests_passed" in doc:
            run["unit_tests_passed"] = doc["unit_tests_passed"]
        if "tests" in doc:
            run["tests"] = doc["tests"]
        days[day] = (run, doc)
    for run, doc in days.values():
        if doc is not None:
            folder = Path(cache) / run["run_id"] / f"pretuned-results-{feed.ALIAS}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "pretuned-bench.json").write_bytes(encode(feed.records(doc)))
        ready.append(run)
