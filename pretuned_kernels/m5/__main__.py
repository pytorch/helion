"""Run the standalone M5 suite. No network is required."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import traceback

from benchmarks.metal import thermal
from benchmarks.metal import timing
import torch

from . import attention
from . import bench
from . import edge_checks
from . import history
from . import linear
import helion


def _digest(sources: list[Path]) -> str:
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def kernel_source_sha() -> str:
    """Identify the checked-in Helion kernels and recipes independently of the timer."""
    folder = Path(__file__).parent
    return _digest(
        sorted(folder.glob("attention*.py")) + sorted(folder.glob("linear*.py"))
    )


def protocol() -> str:
    # Pin the shared Metal helpers alongside the entry point, gate and kernels.
    folder = Path(__file__).parent
    return _digest(
        [*sorted(folder.glob("*.py")), Path(timing.__file__), Path(thermal.__file__)]
    )


def revision(root: Path) -> str:
    root = root.resolve()
    if Path(helion.__file__).resolve() != root / "helion" / "__init__.py":
        raise RuntimeError("Helion import does not match requested checkout")
    if subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain", "--", "helion"]
    ):
        raise RuntimeError("Dirty Helion package; will not attribute to HEAD")
    return subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", required=True, type=Path, help="New local run directory"
    )
    parser.add_argument(
        "--helion", type=Path, default=Path(helion.__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Prior validated report.json; omitted for initial calibration",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 2,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": bench.DEVICE,
        "source_sha": kernel_source_sha(),
        "status": "error",
        "torch": str(torch.__version__),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "protocol": protocol(),
        "timer": "torch.mps.Event",
        "threshold": history.LIMIT,
        "rows": [],
        "errors": [],
    }
    try:
        report["helion_sha"] = revision(args.helion)
        bench.check_device()
        report["cores"] = torch.backends.mps.get_core_count()
        cases = [*attention.cases(), *linear.cases()]
        bench.verify_inventory(cases)
        prior = history.load_baseline(args.baseline, report, cases)
        report["initial_cooldown_s"] = thermal.cool_down()
        try:
            report["edge_checks"] = edge_checks.run()
        except AssertionError as exc:
            report["errors"].append(
                {"kind": "numerics", "id": "edge_checks", "detail": str(exc)[:800]}
            )
            traceback.print_exc()
        print(
            f"{report['helion_sha']} on {bench.DEVICE}, {len(cases)} cases", flush=True
        )
        with (args.out / "measurements.jsonl").open("x") as log:
            for i, case in enumerate(cases, 1):
                name = bench.key(case)
                try:
                    row = history.gate(
                        bench.measure(case), prior, partial(bench.measure, case)
                    )
                    report["rows"].append(row)
                    print(
                        f"{i}/{len(cases)} {name} {row['helion_us']:.2f} us, {row['verdict']}",
                        flush=True,
                    )
                except thermal.Unstable:
                    # One exhausted cooldown stops the sweep, not 290 more waits.
                    raise
                except Exception as exc:
                    row = {
                        "id": name,
                        "kind": "numerics"
                        if isinstance(exc, bench.Incorrect)
                        else "execution",
                        "detail": str(exc)[:800],
                    }
                    report["errors"].append(row)
                    traceback.print_exc()
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
        bench.check_device()
        if not report["errors"] and len(report["rows"]) == len(cases):
            checks = history.stability(report["rows"], prior)
            report["stability"] = checks
            for name, value in checks.items():
                if value > history.LIMIT:
                    report["errors"].append(
                        {"kind": "unstable", "id": name, "detail": f"{value:.2%}"}
                    )
                    print(f"Unstable sweep: {name} {value:.2%}", flush=True)
        report["status"] = history.status(report["rows"], report["errors"], len(cases))
    except Exception as exc:
        report["errors"].append({"kind": "infrastructure", "detail": str(exc)[:800]})
        traceback.print_exc()
    finally:
        history.write_json(args.out / "report.json", report)
    issues = [
        bench.key(row)
        for row in report["rows"]
        if row["verdict"] in ("regression", "inconclusive")
    ]
    print(
        f"{report['status']}: {len(report['rows'])} measured, {len(report['errors'])} errors, flagged: {issues}",
        flush=True,
    )
    return {"baseline": 0, "pass": 0, "regression": 2, "error": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
