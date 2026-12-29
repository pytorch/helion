"""Offline by default. Only an explicitly approved aggregate can reach the fixed endpoint."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import hashlib
from http.client import HTTPSConnection
import os
from pathlib import Path
import stat
import sys

if __name__ == "__main__" and sys.flags.isolated:
    # -I omits the script directory. Only load the validator beside this launcher.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_input as intake  # noqa: E402

HOST = "api.github.com"
ENDPOINT = "/repos/pytorch/helion/actions/workflows/benchmark_m5_ingest.yml/dispatches"


def read_file(path: Path, limit: int) -> bytes:
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as handle:
        intake.check(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), "not a file")
        raw = handle.read(limit + 1)
    intake.check(len(raw) <= limit, "input too large")
    return raw


def project(path: Path) -> bytes:
    """Offline projection. A report cannot be passed to dispatch directly."""
    return intake.encode(intake.speedups(intake.decode(read_file(path, 4_000_000))))


def prepare(path: Path) -> tuple[dict, bytes]:
    raw = read_file(path, intake.MAX_WIRE)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    obj = intake.decode(raw)
    intake.check(isinstance(obj, dict), "expected JSON object")
    doc = intake.receive_speedups(raw, obj.get("helion_sha"), now)
    # Rebuild in fixed order; no report bytes, extra fields, or formatting forwarded.
    clean = {
        k: doc[k] for k in ("schema", "helion_sha", "source_sha", "date", "status")
    }
    clean["speedups"] = {
        kernel: {
            key: doc["speedups"][kernel][key]
            for key in ("geomean", "best_speedup", "wins")
        }
        for kernel in sorted(intake.EXPECTED)
    }
    canonical = intake.encode(clean)
    intake.check(raw == canonical, "not the canonical speedup projection")
    return clean, intake.encode(
        {"ref": "main", "inputs": {"report": canonical.decode("ascii")}}
    )


def dispatch(body: bytes) -> None:
    # Direct fixed HTTPS POST: no gh configuration, proxy environment, GET,
    # redirect following, automatic retries or printing server-supplied content.
    token = os.environ.get("M5_DASHBOARD_TOKEN")
    if not token:
        raise RuntimeError("dedicated publisher identity required")
    conn = HTTPSConnection(HOST, timeout=45)
    try:
        conn.request(
            "POST",
            ENDPOINT,
            body=body,
            headers={
                "Authorization": "Bearer " + token,
                "User-Agent": "helion-m5-aggregates",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
            },
        )
        status = conn.getresponse().status
        if status not in (200, 201, 204):
            raise RuntimeError(f"intake rejected: HTTP {status}")
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dispatch", metavar="CONFIRMED_SHA256")
    action.add_argument("--project-from", type=Path, metavar="REPORT_JSON")
    args = parser.parse_args()
    if args.project_from is not None:
        wire = project(args.project_from)
        with args.payload.open("xb") as f:
            f.write(wire)
        print("Local projection only. Review the payload before dispatch.")
        return
    doc, body = prepare(args.payload)
    digest = hashlib.sha256(intake.encode(doc)).hexdigest()
    print(
        f"{doc['status']} {doc['helion_sha']} {len(doc['speedups'])} aggregates, {len(body)} bytes, SHA256 {digest}"
    )
    if args.dispatch is None:
        print("Dry run only. No GitHub call.")
        return
    intake.check(args.dispatch == digest, "payload not confirmed")
    intake.check(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "use python -I -S -B",
    )
    dispatch(body)
    print("Dispatch accepted. GitHub validates the measured main SHA before ingestion.")


if __name__ == "__main__":
    main()
