#!/usr/bin/env python3
"""Build pretuned-dashboard-data.json from pretuned-kernel nightly artifacts.

Companion to build_dashboard_data.py for the pretuned-kernel suite
(pretuned_kernels/run.py output). Fetches runs of the "Benchmark Pretuned
Dispatch" workflow, downloads each run's pretuned-results-* artifacts, and
aggregates the per-kernel results (including failures and SUMMARY metrics) into
a single JSON the dashboard's Pretuned tab renders with no client-side
computation. Supports incremental updates via --existing-url.

Scheduled runs (GitHub event == "schedule") are treated as the nightly trend;
manual runs of the matrix stay in per-kernel history for context but never
drive the headline numbers. Independent, authenticated feeds add optional
M5 Max and RTX 5090 nightlies outside the GitHub runner fleet.
"""

import argparse
import datetime
import glob
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile

RETENTION_DAYS = 365
EXTERNAL = {"m5-nightly-v1": "m5", "rtx5090-nightly-v1": "rtx5090"}


def get_active_platforms(workflow_path):
    """Extract platform aliases from the pretuned dispatch workflow."""
    try:
        with open(workflow_path) as f:
            return set(re.findall(r"alias:\s*(\S+)", f.read()))
    except OSError:
        return None


def geo_mean(values):
    pos = [v for v in values if v and v > 0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def fmt_delta(curr, prev):
    if not prev or prev == 0 or not curr:
        return None
    return round(((curr - prev) / prev) * 100, 2)


def gh_api(endpoint):
    r = subprocess.run(
        f'gh api "{endpoint}"', shell=True, capture_output=True, text=True
    )
    if r.returncode != 0:
        print(f"Warning: gh api failed for {endpoint}: {r.stderr.strip()}")
        return None
    return json.loads(r.stdout)


def _github_items(endpoint, key):
    items = []
    separator = "&" if "?" in endpoint else "?"
    page = 1
    while True:
        result = gh_api(f"{endpoint}{separator}per_page=100&page={page}")
        if result is None or not isinstance(result.get(key), list):
            return None
        batch = result[key]
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def _platform_jobs(repo, run_id, through_attempt=None):
    """Find each platform's latest execution, including jobs carried across retries."""
    rows = _github_items(f"repos/{repo}/actions/runs/{run_id}/jobs?filter=all", "jobs")
    if rows is None:
        return None
    latest = {}
    for job in sorted(rows, key=lambda j: (j.get("run_attempt", 1), j.get("id", 0))):
        if through_attempt is not None and job.get("run_attempt", 1) > through_attempt:
            continue
        if not job["name"].startswith("run-") or job.get("conclusion") in (None, "skipped", "neutral"):
            continue
        platform = job["name"].split(" / ", 1)[0].removeprefix("run-")
        previous = latest.get(platform)
        # GitHub can list a carried job again with a new id and attempt but
        # its original execution times. Its artifact still belongs to that job.
        if previous and job.get("started_at") and all(
            previous.get(field) == job.get(field)
            for field in ("started_at", "completed_at", "conclusion")
        ):
            continue
        latest[platform] = job
    return latest


def fetch_runs(repo, workflow_name, days, published=None):
    published = published or {}
    workflows = gh_api(f"repos/{repo}/actions/workflows")
    if not workflows:
        return []
    wf_id = next(
        (w["id"] for w in workflows.get("workflows", []) if w["name"] == workflow_name),
        None,
    )
    if not wf_id:
        return []
    cutoff = (
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = []
    for page in itertools.count(1):
        # Filter client-side: status=/created= query filters are unreliable on
        # the GitHub API (intermittently return 0 results).
        data = gh_api(
            f"repos/{repo}/actions/workflows/{wf_id}/runs?per_page=100&page={page}"
        )
        if data is None or not isinstance(data.get("workflow_runs"), list):
            return []
        if not data["workflow_runs"]:
            break
        past_cutoff = False
        for r in data["workflow_runs"]:
            if r["created_at"] < cutoff:
                past_cutoff = True
                break
            previous = published.get(str(r["id"]))
            if r.get("conclusion") is None and previous:
                runs.append({**previous, "_reuse_published": True})
                continue
            if r.get("conclusion") in (
                "success", "failure", "cancelled", "timed_out", "startup_failure",
                "action_required", "stale",
            ):
                # Cron-scheduled runs are the nightly trend. Manual
                # workflow_dispatch runs stay in history but don't drive the
                # headline numbers. Accept both a direct `schedule` event and a
                # bot-driven dispatch (as benchmark_nightly.yml does for the main
                # pipeline) so either wiring tags nightly correctly.
                actor_login = (r.get("actor") or {}).get("login", "")
                is_nightly = (
                    r.get("event") == "schedule"
                    or actor_login == "github-actions[bot]"
                )
                run = {
                    "run_id": str(r["id"]),
                    "run_attempt": r.get("run_attempt", 1),
                    "sha": r["head_sha"][:8],
                    "full_sha": r["head_sha"],
                    "date": r["created_at"],
                    "branch": r.get("head_branch", "main"),
                    "is_nightly": is_nightly,
                }
                attempt = run["run_attempt"]
                if previous and previous.get("run_attempt", 1) == attempt and "platform_attempts" in previous:
                    for name in ("failed_platforms", "platform_attempts", "platform_starts"):
                        run[name] = previous[name]
                else:
                    jobs = _platform_jobs(repo, run["run_id"], attempt)
                    if jobs is None:
                        if previous:
                            runs.append({**previous, "_reuse_published": True})
                        continue
                    run["failed_platforms"] = sorted(
                        ps for ps, job in jobs.items() if job["conclusion"] != "success"
                    )
                    run["platform_attempts"] = {ps: job.get("run_attempt", 1) for ps, job in jobs.items()}
                    run["platform_starts"] = {ps: job.get("started_at") or job.get("created_at") for ps, job in jobs.items()}
                runs.append(run)
        if past_cutoff:
            break
    return runs


def run_cache_dir(cache_dir, run):
    attempt = run.get("run_attempt", 1)
    name = run["run_id"] if attempt == 1 else f"{run['run_id']}-attempt-{attempt}"
    return os.path.join(cache_dir, name)


def download_artifacts(repo, run_id, dest, platform_starts=None):
    """Read each platform's latest listed artifact independently."""
    artifacts = _github_items(f"repos/{repo}/actions/runs/{run_id}/artifacts", "artifacts")
    if artifacts is None:
        return None
    outcomes = {}
    for art in sorted(artifacts, key=lambda a: a["id"], reverse=True):
        name = art["name"]
        if not name.startswith("pretuned-results-"):
            continue
        ps = name.removeprefix("pretuned-results-")
        if ps in EXTERNAL.values():  # Independent feeds own these aliases.
            continue
        start = (platform_starts or {}).get(ps)
        if ps in outcomes or (start and art["created_at"] < start):
            continue
        if art.get("expired"):
            outcomes[ps] = "expired"
            continue
        outcomes[ps] = "unavailable"
        with tempfile.TemporaryFile() as archive:
            proc = subprocess.run(
                ["gh", "api", f"repos/{repo}/actions/artifacts/{art['id']}/zip"],
                stdout=archive,
                stderr=subprocess.DEVNULL,
            )
            if proc.returncode:
                continue
            try:
                with zipfile.ZipFile(archive) as zf:
                    raw = zf.read("pretuned-bench.json")
                if not isinstance(json.loads(raw), list):
                    continue
            except (KeyError, ValueError, zipfile.BadZipFile):
                continue
        art_dir = os.path.join(dest, name)
        os.makedirs(art_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=art_dir, delete=False) as report:
            report.write(raw)
        os.replace(report.name, os.path.join(art_dir, "pretuned-bench.json"))
        outcomes[ps] = "read"
    return outcomes


def _checked_metrics(record):
    """Mark a bad kernel result without discarding any of its healthy siblings."""
    if "error" in record or "geomean" not in record:
        return record
    fields = ("geomean", "best_speedup", "helion_wins", "total")
    values = (record.get(key, 0) for key in fields)
    invalid = any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
    try:
        # Python accepts NaN and Infinity in uploaded JSON. The dashboard's
        # JSON.parse rejects even one nonfinite metric in a baseline breakdown.
        json.dumps(record.get("baselines"), allow_nan=False)
    except (TypeError, ValueError):
        invalid = True
    if not invalid:
        return record
    clean = {k: v for k, v in record.items() if k not in (*fields, "baselines")}
    clean["error"] = "Invalid aggregate or per-baseline metrics in the uploaded benchmark report"
    return clean


def parse_run(run_dir, active_platforms=None, reported_platforms=None, *, external=None, local=False):
    """Parse pretuned-bench.json files in a run directory into kernel entries."""
    kernels = []
    for bench_dir in sorted(glob.glob(os.path.join(run_dir, "pretuned-results-*"))):
        platform_short = os.path.basename(bench_dir).replace("pretuned-results-", "")
        # Ordinary dispatches and the two independent feeds cannot supply one
        # another's data. Only the separate offline preview can mix sources.
        owner = platform_short if platform_short in EXTERNAL.values() else None
        if not local and owner != external:
            continue
        if active_platforms and platform_short not in active_platforms:
            continue
        bench_file = os.path.join(bench_dir, "pretuned-bench.json")
        if not os.path.exists(bench_file):
            continue
        try:
            with open(bench_file) as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(records, list):
            continue
        if reported_platforms is not None:
            reported_platforms.add(platform_short)
        for rec in records:
            if not isinstance(rec, dict) or not isinstance(rec.get("kernel"), str):
                continue
            if "geomean" not in rec and "error" not in rec:
                # Unsupported kernels are intentionally skipped on platforms
                # without a checked-in heuristic.
                continue
            kernel = {
                "kernel": rec["kernel"],
                "platform": rec.get("device", platform_short),
                "platform_short": platform_short,
                "compute": rec.get("compute_capability", ""),
            }
            if "cudagraph" in rec:
                kernel["cudagraph"] = bool(rec["cudagraph"])
            rec = _checked_metrics(rec)
            if "error" in rec:
                kernel["error"] = rec["error"]
            else:
                kernel.update(
                    {
                        "geomean": rec["geomean"],
                        "helion_wins": rec.get("helion_wins", 0),
                        "total": rec.get("total", 0),
                        "best_speedup": rec.get("best_speedup", 0.0),
                        # Per-baseline breakdown for the dashboard dropdown (or
                        # None for single-baseline kernels).
                        "baselines": rec.get("baselines"),
                    }
                )
            kernels.append(kernel)
    return kernels


def build_history_entry(run, k):
    entry = {
        "run_id": run["run_id"],
        "sha": run["sha"],
        "full_sha": run["full_sha"],
        "date": run["date"],
        "branch": run.get("branch", "main"),
        "is_nightly": bool(run.get("is_nightly")),
    }
    if "cudagraph" in k:
        entry["cudagraph"] = bool(k["cudagraph"])
    if "error" in k:
        entry["error"] = k["error"]
    else:
        entry.update(
            {
                "geomean": round(k["geomean"], 4),
                "helion_wins": k["helion_wins"],
                "total": k["total"],
                "best_speedup": round(k["best_speedup"], 4),
                "baselines": k.get("baselines"),
            }
        )
    return entry


def is_nightly_main(run):
    return run.get("is_nightly") and run.get("branch", "main") == "main"


def _published_platforms(data):
    reports = {
        r["run_id"]: set(r.get("reported_platforms", [])) for r in data.get("runs", [])
    }
    # Older published JSON did not store the platforms of each report.
    for entry in data.get("summary", []):
        if platform := entry.get("platform_short"):
            for sample in entry.get("history", []):
                reports.setdefault(sample["run_id"], set()).add(platform)
    return reports


def _platform_attempt(run, platform):
    return run.get("platform_attempts", {}).get(platform, run.get("run_attempt", 1))


def _report_attempt(run, platform):
    """The attempt that produced the saved measurement, if the old format recorded it."""
    return run.get("report_attempts", {}).get(
        platform, run.get("platform_attempts", {}).get(platform, run.get("run_attempt"))
    )


def _same_report_attempt(previous, current, platform):
    measured = _report_attempt(previous, platform)
    target = _platform_attempt(current, platform)
    return measured == target or (measured is None and target == 1)


def build_dashboard_data(cache_dir, runs_meta, existing_data=None, active_platforms=None, *, local=False):
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=RETENTION_DAYS
    )
    runs_meta_sorted = sorted(
        [
            r
            for r in runs_meta
            if datetime.datetime.fromisoformat(r["date"].replace("Z", "+00:00"))
            >= cutoff
        ],
        key=lambda r: r["date"],
    )

    # Index existing history by kernel|platform_short -> {run_id: entry}.
    existing_summary = {}
    existing_history = {}
    for e in (existing_data or {}).get("summary", []):
        if active_platforms and e.get("platform_short", "") not in active_platforms:
            continue
        key = e["kernel"] + "|" + e.get("platform_short", "")
        existing_summary[key] = e
        existing_history.setdefault(key, {}).update(
            {h["run_id"]: _checked_metrics(h) for h in e.get("history", [])}
        )

    runs = []
    reported = {}
    for meta in runs_meta_sorted:
        reported[meta["run_id"]] = set()
        run_dir = run_cache_dir(cache_dir, meta)
        kernels = (
            parse_run(
                run_dir, active_platforms, reported[meta["run_id"]],
                external=EXTERNAL.get(meta.get("source")), local=local,
            )
            if not meta.get("_reuse_published") and os.path.isdir(run_dir) and os.listdir(run_dir)
            else []
        )
        runs.append({**meta, "kernel_count": len(kernels), "kernels": kernels})

    kernel_index = {}
    previous_runs = {r["run_id"]: r for r in (existing_data or {}).get("runs", [])}
    previous_reports = _published_platforms(existing_data or {})
    run_ids_with_data = set()

    for run in runs:
        if run["kernels"]:
            run_ids_with_data.add(run["run_id"])
        for k in run["kernels"]:
            key = f"{k['kernel']}|{k['platform_short']}"
            if key not in kernel_index:
                previous = existing_summary.get(key, {})
                kernel_index[key] = {
                    "kernel": k["kernel"],
                    "platform": k["platform"],
                    "platform_short": k["platform_short"],
                    "compute": k["compute"],
                    "cudagraph": k.get(
                        "cudagraph", previous.get("cudagraph", False)
                    ),
                    "history": [],
                }
            if "cudagraph" in k:
                kernel_index[key]["cudagraph"] = k["cudagraph"]
            kernel_index[key]["history"].append(build_history_entry(run, k))

    # A platform that did not rerun can retain its own saved measurements,
    # even after multiple retries of a sibling or artifact expiry.
    for run in runs:
        run_id = run["run_id"]
        previous = previous_runs.get(run_id, {})
        reusable = {
            ps for ps in previous_reports.get(run_id, ())
            if run.get("_reuse_published") or _same_report_attempt(previous, run, ps) or (
                _report_attempt(previous, ps) is None
                and ps in run.get("expired_reports", ())
            )
        }
        run["reported_platforms"] = sorted(reported[run_id] | reusable)
        run["report_attempts"] = {
            ps: _platform_attempt(run, ps)
            if ps in reported[run_id] or run.get("platform_attempts", {}).get(ps) == 1
            else _report_attempt(previous, ps)
            for ps in run["reported_platforms"]
        }
        for key, cached_runs in existing_history.items():
            ps = existing_summary[key].get("platform_short", "")
            if run_id not in cached_runs or ps in reported[run_id] or ps not in reusable:
                continue
            run["kernel_count"] += 1
            run_ids_with_data.add(run["run_id"])
            if key not in kernel_index:
                prev = existing_summary.get(key, {})
                kernel_index[key] = {
                    "kernel": prev.get("kernel", key.split("|")[0]),
                    "platform": prev.get("platform", "unknown"),
                    "platform_short": prev.get(
                        "platform_short", key.split("|")[1] if "|" in key else ""
                    ),
                    "compute": prev.get("compute", ""),
                    "cudagraph": prev.get("cudagraph", False),
                    "history": [],
                }
            kernel_index[key]["history"].append(cached_runs[run["run_id"]])

    for entry in kernel_index.values():
        entry["history"].sort(key=lambda h: h["date"])

    summary = []
    for key, entry in sorted(kernel_index.items()):
        nightly_history = [h for h in entry["history"] if is_nightly_main(h)]
        latest = nightly_history[-1] if nightly_history else None
        failed = bool(latest and "error" in latest)
        prev = next(
            (h for h in reversed(nightly_history[:-1]) if "geomean" in h), None
        )
        geomean_delta = (
            fmt_delta(latest["geomean"], prev["geomean"])
            if latest and not failed and prev
            else None
        )
        status = (
            "failed"
            if failed
            else "improved"
            if geomean_delta and geomean_delta > 10
            else "regressed"
            if geomean_delta and geomean_delta < -10
            else "unchanged"
        )
        summary.append(
            {
                "kernel": entry["kernel"],
                "platform": entry["platform"],
                "platform_short": entry["platform_short"],
                "compute": entry["compute"],
                "cudagraph": bool(entry.get("cudagraph", False)),
                "has_nightly_data": latest is not None,
                "failed": failed,
                "error": latest.get("error") if failed else None,
                "status": status,
                "geomean_delta_pct": geomean_delta,
                "geomean": latest.get("geomean", 0) if latest else 0,
                "helion_wins": latest.get("helion_wins", 0) if latest else 0,
                "total": latest.get("total", 0) if latest else 0,
                "best_speedup": latest.get("best_speedup", 0) if latest else 0,
                "baselines": latest.get("baselines") if latest and not failed else None,
                "last_seen_date": latest["date"] if latest else None,
                "history": entry["history"],
            }
        )

    nightly_summary = [s for s in summary if s["has_nightly_data"]]
    platforms = sorted({s["platform"] for s in nightly_summary})
    overview_runs = [r for r in runs_meta_sorted if is_nightly_main(r)]
    observed_platforms = {
        ps for r in runs if is_nightly_main(r)
        for ps in (*r.get("reported_platforms", []), *r.get("failed_platforms", []), *r.get("pending_reports", []))
        if not active_platforms or ps in active_platforms
    }
    platform_shorts = sorted({s["platform_short"] for s in nightly_summary} | observed_platforms)
    unique_kernels = sorted({s["kernel"] for s in nightly_summary})
    improved = sum(1 for s in nightly_summary if s["status"] == "improved")
    regressed = sum(1 for s in nightly_summary if s["status"] == "regressed")
    failed = sum(1 for s in nightly_summary if s["failed"])
    successful_summary = [s for s in nightly_summary if not s["failed"]]

    latest_nightly_run = overview_runs[-1] if overview_runs else {}
    output_runs = [
        r for r in runs if (
            r["run_id"] in run_ids_with_data
            or r.get("failed_platforms")
            or r.get("pending_reports")
            or r.get("reported_platforms")
        )
    ]

    return {
        "generated_at": runs[-1]["date"] if runs else "",
        "latest_run": {k: v for k, v in latest_nightly_run.items() if k != "_reuse_published"},
        "runs": [
            {k: v for k, v in r.items() if k not in ("kernels", "_reuse_published")}
            for r in output_runs
        ],
        "platforms": platforms,
        "platform_shorts": platform_shorts,
        "kernels": unique_kernels,
        "stats": {
            "total_kernels": len(unique_kernels),
            "total_combos": len(nightly_summary),
            "num_platforms": len(platforms),
            "improved_count": improved,
            "regressed_count": regressed,
            "failed_count": failed,
            "unchanged_count": sum(
                1 for s in nightly_summary if s["status"] == "unchanged"
            ),
            "geomean": round(
                geo_mean([s["geomean"] for s in successful_summary]), 4
            ),
            "helion_wins": sum(
                1 for s in successful_summary if s["geomean"] > 1.0
            ),
        },
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--workflow-name", default="Benchmark Pretuned Dispatch")
    parser.add_argument(
        "--existing-url",
        default=None,
        help="URL to fetch previous pretuned-dashboard-data.json for incremental updates",
    )
    parser.add_argument(
        "--dispatch-workflow",
        default=".github/workflows/benchmark_pretuned_dispatch.yml",
        help="Path to dispatch workflow to derive active platforms",
    )
    parser.add_argument("--output", default="pretuned-dashboard-data.json")
    args = parser.parse_args()

    active_platforms = get_active_platforms(args.dispatch_workflow)
    if active_platforms:
        print(f"Active platforms: {', '.join(sorted(active_platforms))}")
    else:
        print("Warning: could not read dispatch workflow, showing all platforms")

    existing = {}
    if args.existing_url:
        try:
            with urllib.request.urlopen(args.existing_url, timeout=30) as resp:
                existing = json.load(resp)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            print(f"No previous publication at {args.existing_url}")
    print(f"Existing data: {len(existing.get('runs', []))} runs")

    published = {r["run_id"]: r for r in existing.get("runs", [])}
    runs = fetch_runs(args.repo, args.workflow_name, RETENTION_DAYS, published)
    print(f"Found {len(runs)} runs in last {RETENTION_DAYS} days")

    # Do not let the external feed mask a failure of ordinary run discovery.
    if not runs and any(r.get("source") not in EXTERNAL for r in existing.get("runs", [])):
        print(
            f"ERROR: fetch_runs returned 0 but existing data has "
            f"{len(existing['runs'])} runs. Likely a transient API failure; "
            f"using existing data as-is."
        )
        try:
            encoded = json.dumps(existing, indent=2, allow_nan=False)
        except ValueError:
            # Validate legacy samples before deriving their status and aggregates.
            cached = [{**r, "_reuse_published": True} for r in existing["runs"]]
            allowed = active_platforms.union(EXTERNAL.values()) if active_platforms else None
            recovered = build_dashboard_data(".", cached, existing, allowed)
            encoded = json.dumps(recovered, indent=2, allow_nan=False)
        with open(args.output, "w") as f:
            f.write(encoded)
        return

    cache_dir = "./pretuned-benchmark-cache"
    os.makedirs(cache_dir, exist_ok=True)
    latest_night = max(
        (r["date"][:10] for r in runs if is_nightly_main(r)),
        default=None,
    )
    previous_reports = _published_platforms(existing)
    ready = []
    for r in runs:
        previous = published.get(r["run_id"])
        refresh_nightly = is_nightly_main(r) and r["date"][:10] == latest_night
        attempt = r.get("run_attempt", 1)
        same_attempt = previous and previous.get("run_attempt", 1) == attempt
        if r.get("_reuse_published") or (
            same_attempt and not previous.get("pending_reports") and not refresh_nightly
        ):
            ready.append({**previous, **r, "_reuse_published": True})
            continue
        print(f"Downloading run {r['run_id']} ({r['sha']})...")
        downloaded = download_artifacts(
            args.repo, r["run_id"], run_cache_dir(cache_dir, r), r.get("platform_starts")
        )
        saved = {
            ps for ps in previous_reports.get(r["run_id"], ())
            if previous and _same_report_attempt(previous, r, ps)
        }
        if downloaded is not None:
            # GitHub may stop listing an expired archive. Its expiry still
            # applies when a retry only reran a sibling hardware job.
            prior_expired = {
                ps for ps in (previous or {}).get("expired_reports", ())
                if _platform_attempt(previous, ps) == _platform_attempt(r, ps)
            }
            received = {ps for ps, state in downloaded.items() if state == "read"}
            expired = prior_expired | {ps for ps, state in downloaded.items() if state == "expired"}
            r["expired_reports"] = sorted(expired - received)
            successful = r.get("platform_attempts", {}).keys() - set(r.get("failed_platforms", ()))
            # A failed job may have uploaded a real report before a post-step failed.
            wanted = successful | downloaded.keys()
            pending = wanted - received - expired - saved
        if downloaded is not None and not pending:
            ready.append(r)
        elif previous and (downloaded is None or not (same_attempt and previous.get("pending_reports"))):
            ready.append({**previous, "_reuse_published": True})
        elif downloaded is not None:
            # A cold build can publish its verified sibling. Remember the
            # missing reports so even an older run is retried next time.
            ready.append({**r, "pending_reports": sorted(pending)})

    # Preserve published history when a feed is disabled or GitHub is unavailable.
    allowed = set(active_platforms) if active_platforms else None
    for source, alias in EXTERNAL.items():
        publisher = os.getenv(f"{alias.upper()}_PUBLISHER_ID", "")
        if not publisher and not any(r.get("source") == source for r in existing.get("runs", [])):
            continue
        import m5_input
        import nightly_source
        import rtx5090_input

        feed = {"m5": m5_input, "rtx5090": rtx5090_input}[alias]
        reports = nightly_source.discover(feed, args.repo, publisher, existing, gh_api)
        nightly_source.extend(feed, ready, existing, cache_dir, reports)
        if allowed is not None:
            allowed.add(alias)
    data = build_dashboard_data(cache_dir, ready, existing, allowed)
    with open(args.output, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)

    s = data["stats"]
    print(
        f"Output: {s['total_combos']} combos, {len(data['runs'])} runs, "
        f"{s['improved_count']} improved, {s['regressed_count']} regressed"
    )


if __name__ == "__main__":
    main()
