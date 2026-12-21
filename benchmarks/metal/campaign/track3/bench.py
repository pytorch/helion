# ruff: noqa: ANN401
"""One Track 3 graph in its own process: stock torch.compile and the Helion
arms, each checked, then timed against each other.

    python -m benchmarks.metal.campaign.track3.bench --match '^<id>$' \
        --results DIR [--impls stock helion tuned] [--repeats 6]

Every arm compiles the graph with ``fullgraph=True, dynamic=False``, the
graph's own Inductor policy, ``emulate_precision_casts`` and the options in
``METAL_CAMPAIGN_T3_SHARED_OPTIONS`` (a JSON object, both arms alike); the
Helion arms add ``common.OPTIONS``.  Gate, per arm: the eager MPS output at
the output dtype's tolerance; on a disagreement, a float64 CPU evaluation of
the graph from the same inputs (better-benchmark's anchored threshold) when
memory allows; for the graphs that draw random numbers, ``rng.check``.
Timing: ``common.benchmark`` over the arms that pass (and, with
``METAL_CAMPAIGN_T3_RECORD_FAILED_TIMINGS=1``, those whose numerics fail),
after a ``METAL_CAMPAIGN_T3_WARMUP_S`` warm-up (default 1 s), then
``common.gpu_time``.  One JSON line per graph lands in ``DIR/raw.jsonl``,
the generated code in ``DIR/generated/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
from typing import Callable

from benchmarks.cute.better_benchmark.common import _anchored_leaf
import torch
from torch._inductor.utils import run_and_get_code
from torch.utils._pytree import tree_flatten

from . import common
from .rng import POINTS as RNG_POINTS
from .rng import check as check_rng

WARMUP_S = 1.0

_FP64: dict[tuple[str, str], Any] = {}


def anchored(
    repro_id: str,
    shape: str,
    args: list[Any],
    actual: Any,
    eager: Any,
    *,
    cache: bool = False,
) -> None:
    """Judge ``actual`` against a float64 CPU run of the graph from the same
    inputs (the values the MPS arms saw, not independently drawn ones),
    anchored to the eager MPS output's own error.  With ``cache`` (the arms
    share one set of inputs), one float64 run serves them all."""
    high = _FP64.get((repro_id, shape)) if cache else None
    if high is None:
        module, _, _, _ = common.load(repro_id, shape, target="cpu")
        fp64_args = [
            x.cpu().double()
            if isinstance(x, torch.Tensor) and x.is_floating_point()
            else x.cpu()
            if isinstance(x, torch.Tensor)
            else x
            for x in args
        ]
        high = module.double()(*fp64_args)
        del fp64_args
        if cache:
            _FP64[(repro_id, shape)] = high
    got, got_tree = tree_flatten(actual)
    low, low_tree = tree_flatten(eager)
    refs, ref_tree = tree_flatten(high)
    if got_tree != ref_tree or low_tree != ref_tree:
        raise AssertionError("FP64 reference output tree mismatch")
    for i, (x, y, z) in enumerate(zip(got, low, refs, strict=True)):
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            torch.testing.assert_close(x, y, rtol=0, atol=0)
            continue
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError(f"output {i} metadata mismatch")
        detail, ok = _anchored_leaf(x.cpu(), y.cpu(), z)
        if not ok:
            raise AssertionError(f"output {i} fails FP64 anchor: {detail}")


def compare_distilbert(got: Any, eager: Any) -> dict[str, Any]:
    """sum_sum_85ee747617a6's third leaf is a bf16-rounded column sum
    returned as fp32: rather than judge its association error by the fp32
    tolerance, compare every arm with the same float64 sum of the eager bf16
    terms, within one bf16 ulp."""
    common.compare(got[:2], eager[:2])
    cols = eager[1]
    exact = torch.cat(
        [c.cpu().sum(dim=1, dtype=torch.float64) for c in cols.split(128)]
    )
    rounded = exact.float().to(torch.bfloat16)
    low = torch.nextafter(rounded, torch.full_like(rounded, -torch.inf)).float()
    high = torch.nextafter(rounded, torch.full_like(rounded, torch.inf)).float()
    actual = got[2].cpu()
    agree = (actual >= low) & (actual <= high)
    if not agree.all().item():
        raise AssertionError(
            f"DistilBERT column sum: {(~agree).sum().item()} columns outside one BF16 ULP"
        )
    return {
        "max_abs": (actual - rounded.float()).abs().max().item(),
        "columns_off": (actual != rounded.float()).sum().item(),
        "columns_tested": actual.numel(),
    }


def run(
    repro_id: str,
    shape: str,
    source_dir: Path,
    repeats: int,
    impls: list[str],
) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": repro_id, "shape": shape}
    try:
        instance, cfg, policy, rec["ops"] = common.load(repro_id, shape)
        graph = common.graph_path(repro_id).read_text()
        rec["stateful"] = bool(re.search(r"torch\.ops\.aten\.\w+_\.\w+\(", graph))
        rec["rng"] = bool(
            re.search(
                r"torch\.ops\.(?:prims\.inductor_random|aten\.(?:rand|native_dropout|bernoulli))",
                graph,
            )
        )
        rec["policy"] = policy
        shared_overrides = json.loads(
            os.environ.get("METAL_CAMPAIGN_T3_SHARED_OPTIONS", "{}")
        )
        rec["shared_overrides"] = shared_overrides
        rec["tuner_accuracy_check"] = (
            os.environ.get("HELION_AUTOTUNE_ACCURACY_CHECK", "1") != "0"
        )
        args = common.inputs(cfg)
        storages = {
            a.untyped_storage().data_ptr(): a.untyped_storage().nbytes()
            for a in args
            if isinstance(a, torch.Tensor)
        }
        rec["input_bytes"] = sum(storages.values())
    except Exception as exc:
        rec["input"] = common.error(exc)
        return rec
    rec["eager"] = {}
    ref = None
    try:
        t0 = time.perf_counter()
        ref = instance(*args)
        torch.mps.synchronize()
        rec["eager"].update(status="ok", first_s=time.perf_counter() - t0)
    except Exception as exc:
        rec["eager"].update(status="run-error", **common.error(exc))
    # Only compiled paths are timed; eager is a correctness reference.
    ready: dict[str, Callable[[], object]] = {}
    for name in impls:
        rec[name] = {}
        stage = "compile"
        got = None
        arm_args = common.inputs(cfg) if rec["stateful"] else args
        compiled = None
        try:
            opts = {
                **policy,
                "fx_graph_cache": False,
                "emulate_precision_casts": True,
                **shared_overrides,
            }
            if name in ("helion", "tuned"):
                opts.update(common.OPTIONS)
                opts["helion.autotune_effort"] = "quick" if name == "tuned" else "none"
            compiled = torch.compile(
                instance, fullgraph=True, dynamic=False, options=opts
            )
            t0 = time.perf_counter()
            got, sources = run_and_get_code(compiled, *arm_args)
            torch.mps.synchronize()
            rec[name]["first_s"] = time.perf_counter() - t0
            path = source_dir / f"{repro_id}.{name}.py"
            src = "\n\n".join(sources)
            path.write_text(src)
            n_helion = src.count("@helion.kernel(")
            n_stock = len(re.findall(r"= async_compile\.metal\(", src))
            rec[name].update(
                helion_kernels=n_helion,
                stock_kernels=n_stock,
                extern_calls=len(
                    re.findall(r"(?:extern_kernels\.|torch\.ops\.aten\.)", src)
                ),
            )
            if name in ("helion", "tuned") and (not n_helion or n_stock):
                rec[name].update(status="not-helion")
                continue
            stage = "numerics"
            if rec["rng"]:
                rng = check_rng(
                    repro_id, shape, name, arm_args, got, rounded_diagnostic=True
                )
                rec[name]["rng_check"] = rng
                rec[name]["gate"] = "backend-exact-rng-and-deterministic-consumers"
                passed = rng["pass"]
                if not passed:
                    # Stock Inductor's precision emulation rounds a bf16 dropout's
                    # 1/(1-p) to bf16 (1.109375) where eager keeps it in fp32
                    # (1.1111111): accept an arm with exact masks whose consumers
                    # are exact under that arithmetic, as stock's are.
                    masks = [leaf for leaf, _, _ in RNG_POINTS[repro_id].masks]
                    rounded = rng[
                        "rounded_coefficient_consumer_bad_elements_diagnostic"
                    ]
                    passed = not any(
                        rng["bad_elements_by_leaf"][m] for m in masks
                    ) and not any(rounded.values())
                    if passed:
                        rec[name]["gate"] = (
                            "backend-exact-rng-with-stock-bf16-dropout-scale"
                        )
                rec[name]["status"] = "ok" if passed else "numerics-error"
            elif ref is not None and repro_id == "sum_sum_85ee747617a6":
                rec[name]["fp64_column_gate"] = compare_distilbert(got, ref)
                rec[name]["gate"] = "eager-mps-with-fp64-column-anchor"
                rec[name]["status"] = "ok"
            elif ref is not None:
                try:
                    common.compare(got, ref)
                    rec[name]["gate"] = "eager-mps"
                except AssertionError as eager_error:
                    rec[name]["eager_disagreement"] = str(eager_error)[:700]
                    # The FP64 CPU reference adds about 5x the inputs' bytes (4.8x
                    # measured on T5's attention backward, 1.95 GiB of inputs) for a
                    # few seconds; leave 25% of RAM free through it.
                    ram = common.ram_bytes()
                    cached = not rec["stateful"] and (repro_id, shape) in _FP64
                    if not cached:
                        rec[name]["anchor_free_pct"] = free = (
                            common.memory_free_percent()
                        )
                        if rec["input_bytes"] > 4 * common.GIB or free < 25 + math.ceil(
                            500 * rec["input_bytes"] / ram
                        ):
                            raise
                    anchor_args = common.inputs(cfg) if rec["stateful"] else args
                    anchored(
                        repro_id,
                        shape,
                        anchor_args,
                        got,
                        ref,
                        cache=not rec["stateful"],
                    )
                    rec[name]["gate"] = "cpu-f64-inputs-anchored-to-eager-mps"
                rec[name]["status"] = "ok"
            else:
                rec[name]["status"] = "unvalidated"
            ready[name] = lambda compiled=compiled, arm_args=arm_args: compiled(
                *arm_args
            )
        except Exception as exc:
            rec[name].update(status=f"{stage}-error", **common.error(exc))
            if (
                stage == "numerics"
                and compiled is not None
                and os.environ.get("METAL_CAMPAIGN_T3_RECORD_FAILED_TIMINGS") == "1"
            ):
                ready[name] = lambda compiled=compiled, arm_args=arm_args: compiled(
                    *arm_args
                )
            del got, arm_args
            # Free failed first-call references/cached tensors before the next arm.
            torch.mps.synchronize()
            torch.mps.empty_cache()
    del ref
    torch.mps.empty_cache()
    try:
        warmup_s = float(os.environ.get("METAL_CAMPAIGN_T3_WARMUP_S", WARMUP_S))
        common.benchmark(ready, rec, repeats, warmup_s=warmup_s)
    except Exception as exc:
        rec["timing"] = common.error(exc)
        return rec
    if ready:
        try:
            common.gpu_time(ready, rec, repeats, warmup_s=warmup_s)
        except Exception as exc:
            rec["gpu_timing"] = common.error(exc)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default=".")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument(
        "--impls",
        nargs="+",
        choices=["stock", "helion", "tuned"],
        default=["stock", "helion", "tuned"],
    )
    parser.add_argument("--case-file", type=Path, help="one repro id per line")
    parser.add_argument("--min-memory-free", type=int, default=25)
    parser.add_argument("--max-stream-gib", type=float, default=float("inf"))
    args = parser.parse_args()
    ids = set(args.case_file.read_text().split()) if args.case_file else None
    if len(set(args.impls)) != len(args.impls):
        parser.error("implementations must be unique")
    args.results.mkdir(parents=True, exist_ok=True)
    source_dir = args.results / "generated"
    source_dir.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch._dynamo.config.recompile_limit = 128
    common.check_registration()
    all_points = list(common.points())
    if len(all_points) != 51:
        raise ValueError(f"expected all 51 pinned points, got {len(all_points)}")
    sizes = common.cuda_stream_sizes()
    all_points.sort(key=sizes.__getitem__)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("CPU fallback must be disabled for the MPS benchmark")
    raw = args.results / "raw.jsonl"
    done = (
        {(x["id"], x["shape"]) for x in map(json.loads, raw.read_text().splitlines())}
        if raw.exists()
        else set()
    )
    print(
        torch.__version__,
        torch.version.git_version,
        torch.mps.recommended_max_memory(),
        flush=True,
    )
    with torch.no_grad(), raw.open("a") as f:
        for n, s in all_points:
            if (
                (ids is not None and n not in ids)
                or (n, s) in done
                or not re.search(args.match, n)
                or sizes[n, s] > args.max_stream_gib * common.GIB
            ):
                continue
            free = common.memory_free_percent()
            if free < args.min_memory_free:
                raise SystemExit(
                    f"Stopped before {n}: {free}% system-wide memory free "
                    f"(need {args.min_memory_free}%)."
                )
            print(
                f"start {n} {s}: {sizes[n, s] / common.GIB:.3f} GiB CUDA stream, "
                f"{free}% memory free",
                flush=True,
            )
            rec = run(n, s, source_dir, args.repeats, args.impls)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(
                n,
                s,
                *(
                    f"{k}={rec[k].get('status', rec[k].get('type'))}:{rec[k].get('us', '-')}"
                    for k in ("input", "eager", *args.impls)
                    if k in rec
                ),
                flush=True,
            )
            torch._dynamo.reset()
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
