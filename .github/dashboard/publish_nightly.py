"""Offline by default. Only an explicitly approved aggregate can reach the fixed endpoint."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import hashlib
from http.client import HTTPSConnection
import os
from pathlib import Path
import sys

import nightly_input as wire

HOST = "api.github.com"


def prepare(intake: wire.Feed, path: Path) -> tuple[dict, bytes]:
    raw = wire.read_file(path, wire.MAX_WIRE)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    obj = wire.decode(raw)
    wire.check(isinstance(obj, dict), "expected JSON object")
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
    if "unit_tests_passed" in doc:
        clean["unit_tests_passed"] = doc["unit_tests_passed"]
    if intake.BACKENDS:
        clean["tests"] = {
            backend: {
                key: doc["tests"][backend][key]
                for key in ("passed", "failed", "skipped")
            }
            for backend in intake.BACKENDS
        }
    canonical = wire.encode(clean)
    wire.check(raw == canonical, "not the canonical speedup projection")
    return clean, wire.encode(
        {"ref": "main", "inputs": {"report": canonical.decode("ascii")}}
    )


def dispatch(intake: wire.Feed, body: bytes) -> None:
    # Direct fixed HTTPS POST: no gh configuration, proxy environment, GET,
    # redirect following, automatic retries or printing server-supplied content.
    token = os.environ.get(f"{intake.ALIAS.upper()}_DASHBOARD_TOKEN")
    if not token:
        raise RuntimeError("dedicated publisher identity required")
    conn = HTTPSConnection(HOST, timeout=45)
    try:
        conn.request(
            "POST",
            f"/repos/pytorch/helion/actions/workflows/{intake.WORKFLOW}/dispatches",
            body=body,
            headers={
                "Authorization": "Bearer " + token,
                "User-Agent": f"helion-{intake.ALIAS}-aggregates",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
            },
        )
        status = conn.getresponse().status
        if status not in (200, 201, 204):
            raise RuntimeError(f"intake rejected: HTTP {status}")
    finally:
        conn.close()


def main(intake: wire.Feed) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dispatch", metavar="CONFIRMED_SHA256")
    action.add_argument("--project-from", type=Path, metavar="INPUT")
    args = parser.parse_args()
    if args.project_from is not None:
        raw = intake.project(args.project_from)
        with args.payload.open("xb") as f:
            f.write(raw)
        print("Local projection only. Review the payload before dispatch.")
        return
    doc, body = prepare(intake, args.payload)
    digest = hashlib.sha256(wire.encode(doc)).hexdigest()
    print(
        f"{doc['status']} {doc['helion_sha']} {len(doc['speedups'])} aggregates, {len(body)} bytes, SHA256 {digest}"
    )
    if args.dispatch is None:
        print("Dry run only. No GitHub call.")
        return
    wire.check(args.dispatch == digest, "payload not confirmed")
    wire.check(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "use python -I -S -B",
    )
    dispatch(intake, body)
    print("Dispatch accepted. GitHub validates the measured main SHA before ingestion.")
