"""Wire format and strict checks shared by the independent Pretuned feeds."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING
from typing import Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_WIRE = 2048


class Feed(Protocol):
    """A reviewed dashboard module, never selected by the upload itself."""

    ALIAS: str
    BACKENDS: tuple[str, ...]
    SOURCE: str
    WORKFLOW: str
    EXPECTED: dict

    def project(self, path: Path, /) -> bytes: ...
    def receive_speedups(self, raw: bytes, head: str, created: str) -> dict: ...
    def records(self, doc: dict) -> list[dict]: ...


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def decode(raw: bytes) -> dict:
    def unique(pairs: list) -> dict:
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def invalid(_: str) -> None:
        raise ValueError("invalid JSON number")

    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid
    )


def encode(obj: object) -> bytes:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("ascii")


def timestamp(value: str) -> dt.datetime:
    check(
        isinstance(value, str)
        and bool(
            re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
            )
        ),
        "expected UTC timestamp",
    )
    return dt.datetime.fromisoformat(value[:-1] + "+00:00")


def validate(
    raw: bytes,
    head: str,
    created: str,
    *,
    digest: str,
    expected: dict,
    schemas: dict[int, set[str]],
) -> dict:
    check(len(raw) <= MAX_WIRE, "speedup payload too large")
    doc = decode(raw)
    check(type(doc) is dict, "speedup fields")
    schema = doc.get("schema")
    check(type(schema) is int and schema in schemas, "speedup schema")
    check(
        set(doc)
        == {"schema", "helion_sha", "source_sha", "date", "status", "speedups"}
        | schemas[schema],
        "speedup fields",
    )
    check(doc["source_sha"] == digest, "wrong source digest")
    check(
        isinstance(head, str)
        and bool(re.fullmatch("[a-f0-9]{40}", head))
        and doc["helion_sha"] == head,
        "measurement must match dispatch main SHA",
    )
    check(
        -300 <= (timestamp(created) - timestamp(doc["date"])).total_seconds() <= 86400,
        "measurement age",
    )
    stats = doc["speedups"]
    check(type(stats) is dict and set(stats) == set(expected), "kernel inventory")
    for kernel, values in stats.items():
        check(
            type(values) is dict and set(values) == {"geomean", "best_speedup", "wins"},
            "aggregate fields",
        )
        check(
            type(values["wins"]) is int and 0 <= values["wins"] <= expected[kernel][0],
            "wins",
        )
        for name in ("geomean", "best_speedup"):
            v = values[name]
            check(
                type(v) in (int, float) and 0.0001 <= v <= 1e6 and v == round(v, 4),
                "speedup",
            )
        check(values["geomean"] <= values["best_speedup"], "impossible speedup")
    return doc


def records(doc: dict, device: str, expected: dict) -> list[dict]:
    """Convert verified aggregates to the same format as pretuned_kernels/run.py."""
    result = []
    for kernel, values in sorted(doc["speedups"].items()):
        total, ref, _ = expected[kernel]
        result.append(
            {
                "kernel": kernel,
                "device": device,
                "total": total,
                "geomean": values["geomean"],
                "best_speedup": values["best_speedup"],
                "helion_wins": values["wins"],
                "baselines": {ref: {**values, "total": total}},
            }
        )
    return result


def read_file(path: Path, limit: int) -> bytes:
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as handle:
        check(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), "not a file")
        raw = handle.read(limit + 1)
    check(len(raw) <= limit, "input too large")
    return raw


def ingest(receive: Callable[[bytes, str, str], dict], alias: str) -> None:
    # Never interpolate workflow inputs into shell syntax or checkout paths.
    try:
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        raw = event["inputs"]["report"]
        check(isinstance(raw, str), "expected a JSON string")
        payload = receive(raw.encode(), os.environ["GITHUB_SHA"], now)
        Path(f"{alias}.json").write_bytes(encode(payload))
    except (ValueError, OverflowError, RecursionError, KeyError, TypeError):
        raise SystemExit(f"Rejected {alias} payload") from None
