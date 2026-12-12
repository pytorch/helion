# ruff: noqa: ANN401
"""One large Track 3 graph in its own process, under a unified-memory guard:
stock torch.compile against the Helion arms without an eager reference.

    python -m benchmarks.metal.campaign.track3.large --id <id> --out DIR \
        [--min-free 30] [--arms stock helion]

For the graphs whose eager run does not fit (``oracle.CASES``) and the three
largest sums: every arm is checked against the streamed CPU reference of
``oracle`` where the graph has one (the largest bf16 leaves a row chunk at a
time, never both full device outputs resident), otherwise against stock's
compiled output.  Before each phase the guard requires ``--min-free``
percent of RAM free beyond the phase's own footprint (the case is recorded
as memory-stopped otherwise); tuning, which copies its arguments where the
phase guards cannot see, runs under a watchdog that ends the process at the
floor.  Timing: ``common.benchmark`` over the arms that pass, six samples,
without a warm-up (each call of these graphs moves gigabytes), then
``common.gpu_time``.  One JSON line lands in ``DIR/raw.jsonl``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing_extensions import Self

import torch
from torch._inductor.utils import run_and_get_code
from torch.utils._pytree import tree_leaves

from . import common
from . import oracle

if TYPE_CHECKING:
    from types import TracebackType


class MemoryStopped(RuntimeError):
    pass


class TuningWatchdog:
    """Hold the unified-memory floor through a tuning call, whose argument
    copies the phase guards do not see: below the floor, record the case as
    memory-stopped and end the process (a search cannot be interrupted)."""

    def __init__(self, a: argparse.Namespace, rec: dict[str, Any], floor: int) -> None:
        self.a, self.rec, self.floor = a, rec, floor
        self.stop = threading.Event()
        self.low = 100

    def watch(self) -> None:
        while not self.stop.wait(0.25):
            free = common.memory_free_percent()
            self.low = min(self.low, free)
            if free < self.floor:
                self.rec["tuned"] = {
                    "status": "memory-stopped",
                    "error": f"watchdog during tuning: {free}% free; {self.floor}% floor",
                }
                self.rec["min_observed_system_free_pct"] = min(
                    self.rec.get("min_observed_system_free_pct", 100), free
                )
                with (self.a.out / "raw.jsonl").open("a") as f:
                    f.write(json.dumps(self.rec) + "\n")
                os._exit(75)

    def __enter__(self) -> Self:
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop.set()
        self.thread.join()
        self.rec.setdefault("tuned", {})["min_free_during_tuning_pct"] = self.low


def flush() -> None:
    torch.mps.synchronize()
    gc.collect()
    torch.mps.empty_cache()


def nbytes(obj: Any) -> int:
    storages = {}
    for t in tree_leaves(obj):
        if isinstance(t, torch.Tensor) and t.device.type == "mps":
            s = t.untyped_storage()
            storages[s.data_ptr()] = s.nbytes()
    return sum(storages.values())


def run(a: argparse.Namespace, rec: dict[str, Any]) -> None:
    i, s = a.id, rec["shape"]
    frozen = oracle.CASES.get(i)
    kind = frozen[1] if frozen else None
    full = kind in oracle.WIDE
    total = common.ram_bytes()
    generated = a.out / "generated"
    generated.mkdir(exist_ok=True)
    next_check = 0.0
    min_observed = 100

    def guard(phase: str, *, extra: int = 0, force: bool = True) -> None:
        nonlocal next_check, min_observed
        now = time.monotonic()
        if not force and now < next_check:
            return
        next_check = now + 1
        free = common.memory_free_percent()
        min_observed = min(min_observed, free)
        rec["min_observed_system_free_pct"] = min_observed
        required = a.min_free + math.ceil(extra * 100 / total)
        if free < required:
            raise MemoryStopped(
                f"unified-memory guard at {phase}: {free}% free; {required}% required "
                f"({a.min_free}% floor, {extra} bytes additional)"
            )

    try:
        guard("input", extra=4 * 2**30 if frozen else 0)
        if frozen:
            oracle.verify_case(i, s)
        module, cfg, policy, rec["ops"] = common.load(i, s)
        data = common.inputs(cfg)
        rec["input_bytes"] = nbytes(data)
        flush()
        guard("after input")
        if frozen and not full:
            assert kind is not None
            compact = oracle.compact_reference(kind, data, 8)
        else:
            compact = None
    except MemoryStopped as e:
        rec["input"] = {"status": "memory-stopped", "error": str(e)}
        return
    rec["eager"] = {
        "status": "not-run",
        "reason": "eager OOM on pinned point"
        if frozen
        else "large eager reference excluded for memory safety",
    }
    if "tuned" not in a.arms:
        rec["tuned"] = {
            "status": "not-run",
            "reason": "clone footprint not safe under the existing memory guard",
        }
    ready: dict[str, Callable[..., Any]] = {}
    stock_result = None
    stock_sample = None
    expected_output_bytes = data[0].numel() * 2 if full else 0
    sample_rows = (0, 1, 15, 16, 137, 4095, 4096, 8190, 8191)

    def sample(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(t[r : r + 1].cpu() for r in sample_rows)

    for name in a.arms:
        rec[name] = {}
        stage = "compile"
        got = None
        fn = None
        try:
            flush()
            guard(f"{name} output", extra=expected_output_bytes)
            opt = {**policy, "fx_graph_cache": False, "emulate_precision_casts": True}
            if name in ("helion", "tuned"):
                opt.update(common.OPTIONS)
                opt["helion.autotune_effort"] = "quick" if name == "tuned" else "none"
            fn = torch.compile(module, fullgraph=True, dynamic=False, options=opt)
            t = time.perf_counter()
            if name == "tuned":
                with TuningWatchdog(a, rec, a.min_free):
                    got, src = run_and_get_code(fn, *data)
            else:
                got, src = run_and_get_code(fn, *data)
            torch.mps.synchronize()
            text = "\n\n".join(src)
            (generated / f"{i}.{name}.py").write_text(text)
            nh = text.count("@helion.kernel(")
            ns = len(re.findall(r"= async_compile\.metal\(", text))
            if (name == "stock" and (not ns or nh)) or (
                name != "stock" and (not nh or ns)
            ):
                raise RuntimeError(
                    f"Unexpected generated paths: stock={ns}, Helion={nh}"
                )
            rec[name].update(
                first_s=time.perf_counter() - t, helion_kernels=nh, stock_kernels=ns
            )
            if name == "tuned":
                rec[name]["configs"] = re.findall(r"helion\.Config\([^\n]*\)", text)
            expected_output_bytes = nbytes(got)
            rec[name]["output_bytes"] = expected_output_bytes
            stage = "numerics"
            guard(f"{name} result live")
            if frozen:
                assert kind is not None

                def streamed_check(name: str = name) -> None:
                    guard(f"{name} streamed comparison", force=False)

                leaves = oracle.compare(
                    kind, data, got, 16, compact=compact, check=streamed_check
                )
                rec[name]["streamed_reference"] = leaves
                if not all(v["pass"] for v in leaves):
                    raise AssertionError("independent streamed reference disagrees")
                if name == "stock":
                    if full:
                        stock_sample = sample(got)
                    else:
                        stock_result = got
                    rec[name]["gate"] = "full-independent-streamed-reference"
                elif full:
                    try:
                        if stock_sample is not None:
                            common.compare(
                                sample(got), stock_sample, bf16_valued_fp32=True
                            )
                            rec[name]["stock_sample"] = {
                                "rows": list(sample_rows),
                                "status": "ok",
                            }
                    except AssertionError as e:
                        rec[name]["stock_sample"] = {
                            "rows": list(sample_rows),
                            "status": "disagreement",
                            "error": str(e)[:1000],
                        }
                    rec[name]["gate"] = (
                        "both-full-streamed-reference"
                        if stock_sample is not None
                        else "helion-only-streamed-reference"
                    )
                elif stock_result is not None:
                    try:
                        common.compare(got, stock_result, bf16_valued_fp32=True)
                        rec[name]["gate"] = "stock-direct-plus-streamed-reference"
                    except AssertionError as e:
                        rec[name]["stock_disagreement"] = str(e)[:1000]
                        rec[name]["gate"] = "both-full-streamed-reference"
                else:
                    rec[name]["gate"] = "helion-only-streamed-reference"
            elif name == "stock":
                stock_result = got
                rec[name]["gate"] = "stock-compiled-reference"
            elif stock_result is not None:
                common.compare(got, stock_result, bf16_valued_fp32=True)
                rec[name]["gate"] = "stock-compiled-direct"
            else:
                rec[name]["gate"] = "no-reference"
            rec[name]["status"] = (
                "unvalidated"
                if rec[name]["gate"]
                in ("no-reference", "helion-only-streamed-reference")
                else "ok"
            )
            ready[name] = fn
        except MemoryStopped as e:
            rec[name].update(status="memory-stopped", error=str(e))
        except Exception as e:
            rec[name].update(status=stage + "-error", **common.error(e))
            if stage == "numerics" and fn is not None and got is not None:
                ready[name] = fn
        finally:
            del got
            flush()
        print(i, name, rec[name]["status"], flush=True)
    del stock_result
    flush()
    timed = [n for n in a.arms if n in ready]
    if "stock" in timed and len(timed) > 1:
        try:
            guard("paired timing", extra=expected_output_bytes)
            fns: dict[str, Callable[[], object]] = {
                n: (lambda fn=ready[n]: fn(*data)) for n in timed
            }
            common.benchmark(fns, rec, 6, warmup_s=0.0)
            try:
                common.gpu_time(fns, rec, 6)
            except Exception as e:
                rec["gpu_timing"] = common.error(e)
        except MemoryStopped as e:
            rec["timing"] = {"status": "memory-stopped", "error": str(e)}
        except Exception as e:
            rec["timing"] = {"status": "error", **common.error(e)}
    ok = [
        n
        for n in ("tuned", "helion")
        if n in a.arms and rec[n].get("status") == "ok" and rec[n].get("us")
    ]
    if rec.get("stock", {}).get("status") == "ok" and rec["stock"].get("us") and ok:
        rec["chosen"] = ok[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--min-free", type=int, default=59)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["stock", "helion", "tuned"],
        default=["stock", "helion"],
    )
    a = p.parse_args()
    assert (
        a.min_free >= 30 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
    )
    torch.set_num_threads(2)
    common.check_registration()
    rec = {
        "id": a.id,
        "shape": dict(common.points())[a.id],
        "stock_torch": torch.version.git_version,
        "precision": "emulated",
        "protocol": "guarded-large-stock",
        "arms": a.arms,
        "policy": "no unsafe tuning clones"
        if "tuned" not in a.arms
        else "bounded tuning under a watchdog at the memory floor",
    }
    try:
        with torch.no_grad():
            run(a, rec)
    finally:
        with (a.out / "raw.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
