"""Compare attention backends on the attention-gym variant suite (B200+).

Variants (16 attention flavors from meta-pytorch/attention-gym) are defined in
``attngym_variants.py``; the Helion kernels (canonical flash envelope + inline
score/mask stages) live in ``attngym_kernels.py``. Methodology (steady-state
event-timed do_bench, thermal warmup, fresh-subprocess isolation per impl)
reuses compare_attention_backends helpers.

Impls:
    helion-cute     Helion kernel, HELION_BACKEND=cute (the optimization target)
    helion-triton   Helion kernel, default triton backend (secondary reference)
    flex-triton     torch.compile FlexAttention, Inductor Triton template
    flex-triton-ma  same, mode=max-autotune-no-cudagraphs (stronger baseline)
    flex-cute       FlexAttention experimental CuTeDSL FLASH backend
    flex-*-general  the flex impl of that name with its BlockMask built in the
                    timed call (only the variants whose mask reads tables)
    sdpa            torch SDPA (only variants expressible: gqa-causal)
    fa4             FlashAttention-4 CuTe fwd (only variants expressible)

Every impl of a variant shares the same FLOP model (4*D*unmasked_pairs) and is
checked against a chunked fp32 reference implementing FlexAttention semantics.

Mask tables. The mask of four variants reads tables (global-sw, document,
shared-prefix, flamingo: ``attngym_variants.MASK_TABLES``), which the Helion
kernel takes as arguments of the call. The flex impls build the BlockMask
once, before timing, from the values the tables hold then (``"mask":
"prebuilt"`` in their rows): on these variants the timed call is specialised
to those values and is wrong for others, so ``excluded_baselines.json`` lists
flex-triton and flex-triton-ma there. A listed impl is still timed, its rows
carry the entry (``"excluded"``), and it is no bar for the variant. The
``-general`` impls are the baseline in its place: the same compiled
``flex_attention``, with the BlockMask of every call built inside that call
from the tables' values (``"mask": "per-call"``). The two sides are not
given the tables in one form: a ``-general`` impl's timed call builds the
BlockMask from the tables as the variant defines them, while the Helion
kernel's arguments are per-token tables derived from those before the call
(``attngym_kernels.extras_from_tables``: gathers for shared-prefix and
flamingo), which is not timed.

``--table-check`` (default ``on``) holds every impl of those variants to it
before the timing, once the impl has passed the correctness check: it writes
other valid values into the tables the impl was prepared with, in place,
calls it once and judges the output against the reference for those values,
then puts the benchmark's values back and judges once more (``"table_check"``
in the row, with ``"restored"`` for the second verdict). ``accuracy`` stays
the verdict on the benchmark's tables: the one of the correctness check, or
the second one where that is not PASS, since the timing follows it. An impl
that fails the check is no bar for the variant, listed or not. Observed on a
GB300: flex-triton and flex-triton-ma fail it on the four variants, and
their ``-general`` forms and both Helion kernels, on their default configs,
pass; flex-cute, flex-cute-general and a Helion kernel on a tuned config
have not been run. A row notes where the check's verdict and the record
disagree and where the check ended in an error. ``--table-check only`` runs
the two checks without the harness's timing and without Helion's search (a
Helion impl runs on its default config unless ``--config`` pins one); an
impl is still compiled the way it is timed.

Examples:
    # One impl, one variant, JSON line appended to artifacts file
    CUDA_VISIBLE_DEVICES=6 python benchmarks/cute/compare_attngym_backends.py \
        --variant alibi --impl flex-triton --json out.jsonl

    # Cold full autotune for helion-cute
    CUDA_VISIBLE_DEVICES=6 HELION_AUTOTUNE_EFFORT=full HELION_SKIP_CACHE=1 \
        python benchmarks/cute/compare_attngym_backends.py \
        --variant alibi --impl helion-cute --force-autotune 1 --json out.jsonl

    # All impls for one variant (fresh subprocess per impl)
    CUDA_VISIBLE_DEVICES=6 python benchmarks/cute/compare_attngym_backends.py \
        --variant alibi --impl all --json out.jsonl

    # Correctness only: does the impl follow the mask tables of the call?
    CUDA_VISIBLE_DEVICES=6 python benchmarks/cute/compare_attngym_backends.py \
        --variant document --impl flex-triton-general --table-check only \
        --json out.jsonl
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "cute"))

import attngym_variants as agv  # noqa: E402  # pyrefly: ignore [missing-import]
from benchmarks.cute.better_benchmark.common import (  # noqa: E402
    read_excluded_baselines,
)
import torch  # noqa: E402

HELION_IMPLS = ("helion-cute", "helion-triton")
# FlexAttention with a BlockMask built once, before timing.
FLEX_IMPLS = ("flex-triton", "flex-triton-ma", "flex-cute")
# ... and the same with the BlockMask of every call built in that call, on
# the variants whose mask reads tables (agv.MASK_TABLES).
GENERAL_SUFFIX = "-general"
ALL_IMPLS = (
    "helion-triton",
    "helion-cute",
    "flex-triton",
    "flex-triton-general",
    "flex-triton-ma",
    "flex-triton-ma-general",
    "flex-cute",
    "flex-cute-general",
    "sdpa",
    "fa4",
)
# What ``--impl all`` runs, in this order.
SPAWNED_IMPLS = (
    "helion-cute",
    "helion-triton",
    *(impl for impl in ALL_IMPLS if impl not in HELION_IMPLS),
)
# The baselines of the comparison harnesses in this directory that are
# incorrect in the general case (the format of the better-benchmark suite's
# record, better_benchmark/README.md, Excluded baselines). This harness
# reads its own entries, by variant; the example catalogue's are a record.
EXCLUDED_BASELINES_PATH = Path(__file__).resolve().with_name("excluded_baselines.json")
# Variants each restricted impl supports (flex/helion support everything).
SDPA_VARIANTS = {"gqa-causal"}
FA4_VARIANTS = {"gqa-causal"}
_IMPL_ENV = {
    "helion-cute": {"HELION_BACKEND": "cute"},
    "helion-triton": {"HELION_BACKEND": "triton"},
}


@functools.cache
def excluded_baselines() -> dict[str, dict[str, dict[str, str]]]:
    """``{variant: {impl: {"class", "reason"}}}``: the impls that are
    incorrect in the general case of a variant (``EXCLUDED_BASELINES_PATH``).
    They are timed like the others; their rows carry the entry."""
    excluded: dict[str, dict[str, dict[str, str]]] = {}
    for entry in read_excluded_baselines(EXCLUDED_BASELINES_PATH):
        if entry["harness"] == "attngym":
            variant = excluded.setdefault(entry["variant"], {})
            variant[entry["baseline"]] = {
                "class": entry["class"],
                "reason": entry["reason"],
            }
    return excluded


def _bench_helpers() -> tuple[Callable[..., Any], Callable[..., Any]]:
    import compare_attention_backends as cab  # pyrefly: ignore [missing-import]

    return cab._bench_steady, cab._gpu_warmup


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _tolerance(variant: agv.Variant) -> float:
    return 3e-2 if variant.dtype is torch.bfloat16 else 2e-2


def _check_accuracy(
    variant: agv.Variant, out: torch.Tensor, ref: torch.Tensor
) -> tuple[str, float]:
    diff = (out.float() - ref.float()).abs().max().item()
    return ("PASS" if diff < _tolerance(variant) else "FAIL"), diff


def _error_text(error: Exception) -> str:
    return f"{type(error).__name__}: {str(error)[:300]}"


def _table_check(
    variant: agv.Variant,
    tables: agv.MaskTables,
    fn: Callable[[], torch.Tensor],
    qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    write: Callable[[dict[str, torch.Tensor]], None],
) -> dict[str, Any]:
    """Whether an impl follows the mask tables of the call (the row's
    ``table_check``). ``fn`` is the timed call, prepared with the benchmark's
    tables, and ``write`` puts given tables, in place, into the tensors that
    it was prepared with. The other tables (``tables.other``) are written,
    ``fn`` is called once and its output judged by the harness's tolerance
    against the reference for those tables (``status``, with the largest
    difference and the number of elements beyond the tolerance); then the
    benchmark's tables are written back and the call is judged against their
    reference (``restored``, the verdict on the call as it is timed).

    ``ERROR`` where the check has no verdict (``error`` says why): the two
    references are within the tolerance of each other in every element, so
    that a call which ignored the tables would pass (no call is made), or
    the call raises on the other tables (``restored`` is judged all the
    same). An exception of the call on the benchmark's tables is not caught
    here: it is the row's error, as it would be in the timing."""
    q, k, v = qkv
    score_mod, _ = variant.make_mods(q.device)
    benchmark = tables.make(q.device)
    other = {**benchmark, **tables.other(benchmark)}
    refs = [
        agv.reference_output(variant, q, k, v, score_mod, tables.mask_mod(values))
        for values in (benchmark, other)
    ]
    tolerance = _tolerance(variant)

    def beyond(diff: torch.Tensor) -> int:
        # Not below the tolerance, so that a NaN counts (as in _check_accuracy).
        return int((~(diff < tolerance)).sum().item())

    check: dict[str, Any] = {
        "status": "ERROR",
        "tables_changed": tables.changed,
        "reference_elements_changed": int((refs[0] != refs[1]).sum().item()),
        # What the judge below would count in a call that ignored the tables.
        "reference_elements_beyond_tolerance": beyond(
            (refs[0].float() - refs[1].float()).abs()
        ),
    }
    if not check["reference_elements_beyond_tolerance"]:
        check["error"] = (
            "the references for the two sets of tables are within the tolerance "
            "of each other: a call that ignored the tables would pass"
        )
        return check
    try:
        write(other)
        diff = (fn().float() - refs[1].float()).abs()
        count = beyond(diff)
        check.update(
            status="FAIL" if count else "PASS",
            max_abs_diff=diff.max().item(),
            elements_beyond_tolerance=count,
            elements=diff.numel(),
        )
        del diff
    except Exception as error:
        check["error"] = _error_text(error)
    finally:
        write(benchmark)
    check["restored"], check["restored_max_abs_diff"] = _check_accuracy(
        variant, fn(), refs[0]
    )
    return check


def _marked(result: dict[str, Any]) -> dict[str, Any]:
    """``result`` with what the exclusion record says of its impl on its
    variant (``excluded``), and a note where the table check and the record
    disagree (a baseline that fails the check is incorrect in the general
    case and belongs in the record, and a listed one that passes does not),
    where a Helion kernel fails the check, where the check ended in an
    error, and where the call was wrong on the benchmark's tables once the
    check had written them back. A note says what the check saw, not why."""
    excluded = excluded_baselines().get(result["variant"], {}).get(result["impl"])
    if excluded is not None:
        result["excluded"] = excluded
    check = result.get("table_check", {})
    status = check.get("status")
    notes = []
    if status == "FAIL" and result["impl"] in HELION_IMPLS:
        notes.append(
            "fails the table check: the Helion kernel is wrong on other values "
            "of its table arguments"
        )
    elif status == "FAIL" and excluded is None:
        notes.append(
            "fails the table check (wrong on other values of the mask tables) "
            "and is not in excluded_baselines.json"
        )
    elif status == "PASS" and excluded is not None:
        notes.append("passes the table check although excluded_baselines.json lists it")
    elif status == "ERROR":
        notes.append(f"the table check ended in an error: {check['error']}")
    if check.get("restored", "PASS") != "PASS":
        notes.append(
            "wrong on the benchmark's tables once the table check had written "
            "them back: accuracy is that verdict"
        )
    for note in notes:
        result.setdefault("notes", []).append(note)
        print(f"WARNING: {result['variant']} / {result['impl']} {note}", flush=True)
    return result


def _result(
    args: argparse.Namespace,
    variant: agv.Variant,
    stats: dict[str, Any] | None,
    *,
    accuracy: str,
    max_abs_diff: float | None,
    config: str | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda")
    flops = agv.variant_flops(variant, device)
    payload: dict[str, Any] = {
        "variant": variant.name,
        "impl": args.impl,
        "shape": {
            "b": variant.b,
            "hq": variant.hq,
            "hkv": variant.hkv,
            "m": variant.m,
            "n": variant.n,
            "d": variant.d,
            "dtype": str(variant.dtype).replace("torch.", ""),
        },
        "flops": flops,
        "gpu": torch.cuda.get_device_name(),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "helion_commit": _git_commit(),
        "accuracy": accuracy,
        "max_abs_diff": max_abs_diff,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "autotune_effort": os.environ.get("HELION_AUTOTUNE_EFFORT", "default"),
        "skip_cache": os.environ.get("HELION_SKIP_CACHE", ""),
        "force_autotune": bool(args.force_autotune),
        "input_seed": args.seed,
    }
    if stats is not None:
        payload.update(
            {
                "best_ms": stats["best_ms"],
                "median_ms": stats["median_ms"],
                "mean_ms": stats["mean_ms"],
                "std_ms": stats["std_ms"],
                "runs_ms": stats["runs_ms"],
                "best_tflops": flops / stats["best_ms"] / 1e9,
                "median_tflops": flops / stats["median_ms"] / 1e9,
            }
        )
    if config is not None:
        payload["config"] = config
    if notes:
        payload["notes"] = notes
    return payload


def _skipped(
    args: argparse.Namespace, variant: agv.Variant, reason: str
) -> dict[str, Any]:
    return {
        "variant": variant.name,
        "impl": args.impl,
        "accuracy": "SKIP",
        "skip_reason": reason,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _flex_call(
    impl: str, variant: agv.Variant, device: torch.device, seed: int = 0
) -> tuple[
    Callable[[], torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Callable[[dict[str, torch.Tensor]], None],
    list[str],
    str | None,
]:
    """The timed call of a flex impl, its inputs (of ``seed``), the writer
    of the mask tables that it holds, the row's notes and how the BlockMask
    is made (the row's ``mask``; None for a variant without a mask). A
    ``-general`` impl builds it inside the call, from the tables' values of
    that call (``per-call``); the others use the one built here, from the
    values the tables hold now (``prebuilt``)."""
    from torch.nn.attention.flex_attention import flex_attention

    general = impl.endswith(GENERAL_SUFFIX)
    impl = impl.removesuffix(GENERAL_SUFFIX)
    q, k, v = agv.make_qkv(variant, device, seed=seed)
    score_mod, mask_mod = variant.make_mods(device)
    held: dict[str, torch.Tensor] = {}
    tables = agv.MASK_TABLES.get(variant.name)
    if tables is not None:
        # The mask over tables that are held here: the table check writes
        # into them, as a caller would between two calls.
        held = tables.make(device)
        mask_mod = tables.mask_mod(held)
    build_block_mask = agv.block_mask_builder(variant, device)
    backend = "FLASH" if impl == "flex-cute" else "TRITON"
    notes = [f"FlexAttention BACKEND={backend}"]
    if impl == "flex-cute":
        import compare_attention_backends as cab  # pyrefly: ignore [missing-import]

        cab._import_fa4()
    mode = None
    if impl == "flex-triton-ma":
        mode = "max-autotune-no-cudagraphs"
        notes.append("torch.compile mode=max-autotune-no-cudagraphs")
    compiled = torch.compile(flex_attention, fullgraph=True, mode=mode)
    kernel_options: Any = {"BACKEND": backend}

    def attend(block_mask: object) -> torch.Tensor:
        return compiled(  # pyrefly: ignore [no-matching-overload]
            q,
            k,
            v,
            score_mod=score_mod,
            block_mask=block_mask,
            enable_gqa=variant.enable_gqa,
            kernel_options=kernel_options,
        )

    if general:
        notes.append("BlockMask built in the timed call from the mask tables")

        def fn() -> torch.Tensor:
            # Nothing that depends on the tables' values is computed before
            # this call.
            return attend(build_block_mask(mask_mod))

    else:
        block_mask = None if mask_mod is None else build_block_mask(mask_mod)

        def fn() -> torch.Tensor:
            return attend(block_mask)

    def write_tables(values: dict[str, torch.Tensor]) -> None:
        for name, table in held.items():
            table.copy_(values[name])

    mask = None if mask_mod is None else "per-call" if general else "prebuilt"
    return fn, (q, k, v), write_tables, notes, mask


def _benchmark_flex(args: argparse.Namespace, variant: agv.Variant) -> dict[str, Any]:
    general = args.impl.endswith(GENERAL_SUFFIX)
    if general and variant.name not in agv.MASK_TABLES:
        return _skipped(
            args,
            variant,
            "the mask reads no table: the prebuilt BlockMask is general here",
        )
    fn, qkv, write_tables, notes, mask = _flex_call(
        args.impl, variant, torch.device("cuda"), args.seed
    )
    result = _run_impl(args, variant, fn, qkv, notes=notes, write_tables=write_tables)
    if mask is not None:
        result["mask"] = mask
    return result


def _benchmark_sdpa(args: argparse.Namespace, variant: agv.Variant) -> dict[str, Any]:
    if variant.name not in SDPA_VARIANTS:
        return _skipped(args, variant, "variant not expressible with SDPA")
    device = torch.device("cuda")
    q, k, v = agv.make_qkv(variant, device, seed=args.seed)

    def fn() -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=variant.enable_gqa
        )

    return _run_impl(args, variant, fn, (q, k, v), notes=["torch SDPA"])


def _benchmark_fa4(args: argparse.Namespace, variant: agv.Variant) -> dict[str, Any]:
    if variant.name not in FA4_VARIANTS:
        return _skipped(args, variant, "variant not expressible with FA4")
    import compare_attention_backends as cab  # pyrefly: ignore [missing-import]

    try:
        fc = cab._import_fa4()
    except Exception as e:
        return _skipped(args, variant, f"FA4 import failed: {e}")
    device = torch.device("cuda")
    q, k, v = agv.make_qkv(variant, device, seed=args.seed)
    # FA4 takes [B, S, H, D]
    qt = q.transpose(1, 2).contiguous()
    kt = k.transpose(1, 2).contiguous()
    vt = v.transpose(1, 2).contiguous()

    def fn() -> torch.Tensor:
        out, _lse = fc.flash_attn_func(qt, kt, vt, softmax_scale=None, causal=True)
        return out.transpose(1, 2)

    return _run_impl(args, variant, fn, (q, k, v), notes=["FA4 cute fwd"])


def _benchmark_helion(args: argparse.Namespace, variant: agv.Variant) -> dict[str, Any]:
    backend = "cute" if args.impl == "helion-cute" else "triton"
    assert os.environ.get("HELION_BACKEND", "triton") == backend, (
        f"run {args.impl} with HELION_BACKEND={backend} (subprocess mode does this)"
    )
    from attngym_kernels import extras_from_tables  # pyrefly: ignore [missing-import]
    from attngym_kernels import kernel_call_args  # pyrefly: ignore [missing-import]

    import helion

    device = torch.device("cuda")
    q, k, v = agv.make_qkv(variant, device, seed=args.seed)
    kernel, call_args = kernel_call_args(variant.name, q, k, v, device)
    bound = kernel.bind(call_args)  # type: ignore[attr-defined]
    notes = [f"HELION_BACKEND={backend}"]
    if args.config:
        config = helion.Config.from_json(Path(args.config).read_text())
        bound.set_config(config)
        notes.append(f"pinned config from {args.config}")
    elif args.table_check == "only":
        # Correctness alone: no search.
        config = bound.config_spec.default_config()
        bound.set_config(config)
        notes.append("default config, no search (--table-check only)")
    else:
        t0 = time.time()
        config = bound.autotune(call_args, force=bool(args.force_autotune))
        notes.append(f"autotune wall {time.time() - t0:.0f}s")
    config_json = config.to_json()
    if args.save_config:
        save_path = Path(args.save_config)
        if save_path.is_dir():
            save_path = save_path / f"{variant.name}.{args.impl}.json"
        save_path.write_text(config_json)

    def fn() -> torch.Tensor:
        return bound(*call_args)

    def write_tables(values: dict[str, torch.Tensor]) -> None:
        # The kernel's table arguments, between the tensors and the stage.
        extras = extras_from_tables(variant.name, values)
        for held, value in zip(call_args[3:-1], extras, strict=True):
            held.copy_(value)  # type: ignore[attr-defined]

    return _run_impl(
        args,
        variant,
        fn,
        (q, k, v),
        config=config_json,
        notes=notes,
        write_tables=write_tables,
    )


def _run_impl(
    args: argparse.Namespace,
    variant: agv.Variant,
    fn: Callable[[], torch.Tensor],
    qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    config: str | None = None,
    notes: list[str] | None = None,
    write_tables: Callable[[dict[str, torch.Tensor]], None] | None = None,
) -> dict[str, Any]:
    """Check ``fn`` against the reference and time it. ``write_tables`` puts
    given mask tables, in place, into the tensors ``fn`` was prepared with
    (an impl of a variant whose mask reads tables passes it): the table
    check runs with it, behind a correctness check that passes (the check
    says nothing of a call that is wrong on the benchmark's tables). The
    timing follows the check, so ``accuracy`` is the check's verdict on the
    benchmark's tables written back where that is not PASS."""
    bench_steady, _gpu_warmup = _bench_helpers()
    accuracy = "SKIP"
    max_abs_diff = None
    table_check = None
    if not args.skip_correctness:
        q, k, v = qkv
        score_mod, mask_mod = variant.make_mods(q.device)
        ref = agv.reference_output(variant, q, k, v, score_mod, mask_mod)
        out = fn()
        accuracy, max_abs_diff = _check_accuracy(variant, out, ref)
        del ref, out
        torch.cuda.empty_cache()
        tables = agv.MASK_TABLES.get(variant.name)
        if (
            args.table_check != "off"
            and accuracy == "PASS"
            and tables is not None
            and write_tables is not None
        ):
            table_check = _table_check(variant, tables, fn, qkv, write_tables)
            if table_check.get("restored", "PASS") != "PASS":
                accuracy = table_check["restored"]
                max_abs_diff = table_check["restored_max_abs_diff"]
            torch.cuda.empty_cache()
    stats = None
    if args.table_check != "only":
        stats = bench_steady(
            fn,
            num_runs=args.num_runs,
            warmup_ms=args.warmup_ms,
            rep_ms=args.rep_ms,
            cooldown_max_temp_c=args.cooldown_temp if args.cooldown_temp > 0 else None,
        )
    result = _result(
        args,
        variant,
        stats,
        accuracy=accuracy,
        max_abs_diff=max_abs_diff,
        config=config,
        notes=notes,
    )
    if table_check is not None:
        result["table_check"] = table_check
    return result


def _run_single(args: argparse.Namespace) -> dict[str, Any]:
    variant = agv.VARIANTS[args.variant]
    if args.impl in HELION_IMPLS:
        result = _benchmark_helion(args, variant)
    elif args.impl.removesuffix(GENERAL_SUFFIX) in FLEX_IMPLS:
        result = _benchmark_flex(args, variant)
    elif args.impl == "sdpa":
        result = _benchmark_sdpa(args, variant)
    elif args.impl == "fa4":
        result = _benchmark_fa4(args, variant)
    else:
        raise SystemExit(f"unknown impl {args.impl!r}")
    return result


def _spawn(args: argparse.Namespace, variant: str, impl: str) -> dict[str, Any]:
    """Run one (variant, impl) in a fresh subprocess; return its result."""
    out_path = Path(args.json or "attngym_results.jsonl").with_suffix(
        f".{variant}.{impl}.tmp.json"
    )
    out_path.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--variant",
        variant,
        "--impl",
        impl,
        "--json",
        str(out_path),
        "--num-runs",
        str(args.num_runs),
        "--warmup-ms",
        str(args.warmup_ms),
        "--rep-ms",
        str(args.rep_ms),
        "--cooldown-temp",
        str(args.cooldown_temp),
        "--seed",
        str(args.seed),
        "--force-autotune",
        str(int(args.force_autotune)),
        "--skip-correctness",
        str(int(args.skip_correctness)),
        "--table-check",
        args.table_check,
    ]
    if args.config:
        cmd += ["--config", args.config]
    if args.save_config:
        cmd += ["--save-config", args.save_config]
    env = dict(os.environ)
    env.pop("HELION_BACKEND", None)
    env.update(_IMPL_ENV.get(impl, {}))
    print(f"=== spawn {variant} / {impl} ===", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        # The child wrote no row: the record's mark is put on this one.
        return _marked(
            {
                "variant": variant,
                "impl": impl,
                "accuracy": "ERROR",
                "skip_reason": f"subprocess exit {proc.returncode}",
            }
        )
    result = json.loads(out_path.read_text())
    out_path.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default=None, help="variant name or 'all'")
    parser.add_argument("--impl", default=None, help="impl name or 'all'")
    parser.add_argument("--impls", default=None, help="comma list for --variant all")
    parser.add_argument("--json", default=None, help="append result JSON lines here")
    parser.add_argument("--num-runs", type=int, default=5)
    parser.add_argument("--warmup-ms", type=int, default=1000)
    parser.add_argument("--rep-ms", type=int, default=500)
    parser.add_argument("--cooldown-temp", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-autotune", type=int, default=0)
    parser.add_argument("--skip-correctness", type=int, default=0)
    parser.add_argument(
        "--table-check",
        choices=("on", "off", "only"),
        default="on",
        help="on the variants whose mask reads tables: check, behind a "
        "correctness check that passes and before the timing, that the impl "
        "follows other values written into those tables (on, the default; "
        "not with --skip-correctness 1), do not (off), or run the two checks "
        "without the harness's timing and without Helion's search (only)",
    )
    parser.add_argument("--config", default=None, help="path to Config JSON to pin")
    parser.add_argument(
        "--save-config",
        default=None,
        help="write a Helion impl's winning Config JSON to this file, or as "
        "<variant>.<impl>.json into this directory (a directory is required "
        "when more than one (variant, impl) runs)",
    )
    args = parser.parse_args()
    if args.table_check == "only":
        # It runs the checks alone, a Helion impl on its default config: no
        # Helion search to force and no winning config to save.
        given = {
            "--skip-correctness": args.skip_correctness,
            "--force-autotune": args.force_autotune,
            "--save-config": args.save_config,
        }
        for flag in (flag for flag, value in given.items() if value):
            parser.error(
                "--table-check only runs the checks, without Helion's search: "
                f"drop {flag}"
            )

    if not (args.impl or args.impls):
        parser.error("--impl or --impls required")
    every_variant = args.variant in (None, "all")
    variants = list(agv.VARIANTS) if every_variant else [args.variant]
    if args.impl == "all" or args.impls or every_variant:
        if args.impls:
            impls = args.impls.split(",")
        else:
            impls = list(SPAWNED_IMPLS) if args.impl == "all" else [args.impl]
        if (
            args.save_config
            and len(variants) * len(impls) > 1
            and not Path(args.save_config).is_dir()
        ):
            # Every child gets the path: a file would hold the last one's.
            parser.error(
                "--save-config must be an existing directory when more than one "
                "(variant, impl) runs: each Helion impl writes its "
                "<variant>.<impl>.json there"
            )
        results = []
        for variant in variants:
            for impl in impls:
                result = _spawn(args, variant, impl)
                results.append(result)
                if args.json:
                    with open(args.json, "a") as f:
                        f.write(json.dumps(result) + "\n")
                med = result.get("median_ms")
                tflops = result.get("median_tflops")
                tables = result.get("table_check", {}).get("status")
                print(
                    f"{variant:16s} {impl:22s} acc={result.get('accuracy'):5s} "
                    f"med={med if med is None else f'{med:.4f}'}ms "
                    f"tflops={tflops if tflops is None else f'{tflops:.1f}'}"
                    + ("" if tables is None else f" table-check={tables}")
                    + (" excluded" if "excluded" in result else ""),
                    flush=True,
                )
        return

    try:
        result = _run_single(args)
    except Exception as e:
        import traceback

        traceback.print_exc()
        result = {
            "variant": args.variant,
            "impl": args.impl,
            "accuracy": "ERROR",
            "skip_reason": _error_text(e),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    line = json.dumps(_marked(result))
    if args.json:
        if ".tmp." in args.json:
            Path(args.json).write_text(line + "\n")
        else:
            with open(args.json, "a") as f:
                f.write(line + "\n")
    print(line, flush=True)


if __name__ == "__main__":
    main()
