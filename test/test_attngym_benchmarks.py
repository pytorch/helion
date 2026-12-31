from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute import attngym_campaign
from benchmarks.cute import compare_attngym_backends as harness
from benchmarks.cute import example_cases
from benchmarks.cute.better_benchmark import common
import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# The harness imports its siblings by their file names: these are the modules
# it uses.
import attngym_kernels as agk  # pyrefly: ignore [missing-import]  # isort: skip

agv = harness.agv

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")


def _rows(variant: Any, count: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
    """Some query rows of a variant against every key column."""
    gen = torch.Generator().manual_seed(0)
    rows = torch.randint(0, variant.m, (count,), generator=gen)[:, None]
    return rows, torch.arange(variant.n)[None, :]


def _mask(mask_mod: Callable[..., torch.Tensor], variant: Any) -> torch.Tensor:
    zero = torch.zeros((), dtype=torch.int32)
    return mask_mod(zero, zero, *_rows(variant))


def test_the_record_lists_the_prebuilt_flex_impls_of_the_table_mask_variants() -> None:
    entries = common.read_excluded_baselines(harness.EXCLUDED_BASELINES_PATH)
    assert {entry["harness"] for entry in entries} == {"attngym", "example_catalogue"}
    excluded = harness.excluded_baselines()
    # The variants whose mask reads tables, and no other.
    assert set(excluded) == set(agv.MASK_TABLES)
    assert set(agv.MASK_TABLES) <= set(agv.VARIANTS)
    for impls in excluded.values():
        assert set(impls) == {"flex-triton", "flex-triton-ma"}
        for impl, entry in impls.items():
            # A flex impl with a prebuilt BlockMask, which has a general form.
            assert impl in harness.FLEX_IMPLS
            assert impl + harness.GENERAL_SUFFIX in harness.ALL_IMPLS
            assert set(entry) == {"class", "reason"}
    # The example catalogue's entries name modules of the catalogue and
    # baselines of its own provider.
    for entry in entries:
        if entry["harness"] == "example_catalogue":
            assert entry["module"] in example_cases.CUSTOM
            assert entry["baseline"].startswith("baselines:")


def test_every_flex_impl_has_a_general_form_right_behind_it() -> None:
    for impls in (
        harness.ALL_IMPLS,
        harness.SPAWNED_IMPLS,
        attngym_campaign.DEFAULT_IMPLS,
    ):
        for impl in harness.FLEX_IMPLS:
            at = impls.index(impl)
            assert impls[at + 1] == impl + harness.GENERAL_SUFFIX
        assert len(set(impls)) == len(impls)
    assert set(harness.SPAWNED_IMPLS) == set(harness.ALL_IMPLS)
    assert set(attngym_campaign.DEFAULT_IMPLS) == set(harness.ALL_IMPLS)
    assert harness.SPAWNED_IMPLS[:2] == ("helion-cute", "helion-triton")


def test_a_general_impl_is_skipped_where_the_mask_reads_no_table() -> None:
    args = argparse.Namespace(impl="flex-triton-general")
    row = harness._benchmark_flex(args, agv.VARIANTS["sliding-window"])
    assert row["accuracy"] == "SKIP" and "reads no table" in row["skip_reason"]
    assert "mask" not in row and "excluded" not in harness._marked(row)


@pytest.mark.parametrize("name", sorted(agv.MASK_TABLES))
def test_the_other_tables_change_the_mask_and_the_kernels_arguments(name: str) -> None:
    variant = agv.VARIANTS[name]
    tables = agv.MASK_TABLES[name]
    held = tables.make(CPU)
    other = {**held, **tables.other(held)}
    assert set(other) == set(held) and tables.changed
    for key, table in held.items():
        assert other[key].shape == table.shape and other[key].dtype == table.dtype
    # The benchmark's tables give the variant's own mask.
    _, own = variant.make_mods(CPU)
    mask_mod = tables.mask_mod(held)
    benchmark = _mask(mask_mod, variant)
    assert torch.equal(benchmark, _mask(own, variant))
    changed = _mask(tables.mask_mod(other), variant)
    assert not torch.equal(changed, benchmark)

    # The Helion kernel's table arguments are those of the benchmark, and
    # for either set of tables its stage keeps what the mask keeps
    # (attngym_kernels.TABLE_KEEPS, the stages in torch): the mask of the
    # autotune baseline's reference for those arguments.
    extras = agk.extras_from_tables(name, held)
    made = agk.make_extras(name, CPU)
    assert len(extras) == len(made) > 0
    for derived, argument in zip(extras, made, strict=True):
        assert derived.dtype == argument.dtype and torch.equal(derived, argument)
    for values, mask in ((held, benchmark), (other, changed)):
        arguments = agk.extras_from_tables(name, values)
        score_mod, kept = agk.reference_mods(name, CPU, arguments)
        assert score_mod is None and torch.equal(_mask(kept, variant), mask)

    # Written into the held tables in place, the other values are what the
    # mask over those tables reads; a mask taken before is of the old ones.
    for key, table in held.items():
        table.copy_(other[key])
    assert torch.equal(_mask(mask_mod, variant), changed)
    with pytest.raises(KeyError, match="no mask tables"):
        agk.extras_from_tables("alibi", held)


def test_the_autotune_baseline_is_the_reference_for_the_tables_of_the_call() -> None:
    # The first 96 text tokens and image tokens of flamingo: every key is
    # visible with the benchmark's tables and none with the other ones.
    variant = dataclasses.replace(
        agv.VARIANTS["flamingo"], b=1, hq=2, hkv=2, m=96, n=96
    )
    q, k, v = agv.make_qkv(variant, CPU, seed=0)
    tables = agv.MASK_TABLES["flamingo"]
    benchmark = tables.make(CPU)
    stage = agk.stage_flamingo
    outputs = []
    for values in (benchmark, {**benchmark, **tables.other(benchmark)}):
        arguments = agk.extras_from_tables("flamingo", values)
        outputs.append(agk._shared_baseline(q, k, v, *arguments, stage))
        mask_mod = tables.mask_mod(values)
        reference = agv.reference_output(variant, q, k, v, None, mask_mod)
        assert torch.equal(outputs[-1], reference)
    assert outputs[0].abs().max() > 0 and not outputs[1].any()


@pytest.mark.parametrize("name", sorted(agk.TABLE_BIASES))
def test_the_autotune_baseline_reads_a_score_stages_tables(name: str) -> None:
    # alibi and sandwich: the bias of the reference over the kernel's table
    # arguments is the variant's own for the benchmark's arguments, and
    # follows other ones.
    variant = agv.VARIANTS[name]
    own, causal = variant.make_mods(CPU)
    extras = agk.make_extras(name, CPU)
    score_mod, mask_mod = agk.reference_mods(name, CPU, extras)
    rows, columns = _rows(variant, count=8)
    zero = torch.zeros((), dtype=torch.int32)
    score = torch.zeros(rows.shape[0], variant.n)
    assert torch.equal(_mask(mask_mod, variant), _mask(causal, variant))
    for head in (0, 5, 15):
        h = torch.tensor(head)
        bias = score_mod(score, zero, h, rows, columns)
        torch.testing.assert_close(bias, own(score, zero, h, rows, columns))
        doubled = agk.reference_mods(name, CPU, (2 * extras[0], *extras[1:]))[0]
        torch.testing.assert_close(doubled(score, zero, h, rows, columns), 2 * bias)


# A small variant whose mask reads a table, for the checks below: a window
# of 4 around the diagonal, and six global tokens.
_SMALL = dataclasses.replace(agv.VARIANTS["global-sw"], b=1, hq=2, hkv=2, m=96, n=96)


def _small_is_global(device: torch.device) -> dict[str, torch.Tensor]:
    is_global = torch.zeros(96, dtype=torch.bool, device=device)
    is_global[:6] = True
    return {"is_global": is_global}


_SMALL_TABLES = agv.MaskTables(
    _small_is_global,
    lambda t: agv.make_global_sliding_window(4, t["is_global"]),
    lambda t: {"is_global": torch.roll(t["is_global"], 40)},
    "is_global rolled by 40 positions",
)


def _prepared(
    per_call: bool,
    qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[
    Callable[[], torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Callable[[dict[str, torch.Tensor]], None],
    dict[str, torch.Tensor],
]:
    """A stand-in for an impl of ``_SMALL``, prepared with the benchmark's
    tables: its call, its inputs (``qkv``, or the harness's), the writer of
    its tables and the tables. ``per_call`` reads the tables in the call;
    otherwise the call uses the mask that was computed from them when it was
    prepared, as a call with a prebuilt BlockMask uses the block structure."""
    if qkv is None:
        qkv = agv.make_qkv(_SMALL, CPU, seed=0)
    held = _SMALL_TABLES.make(CPU)
    mask_mod = _SMALL_TABLES.mask_mod(held)
    zero = torch.zeros((), dtype=torch.int32)
    prebuilt = mask_mod(zero, zero, torch.arange(96)[:, None], torch.arange(96)[None])

    def stale(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return prebuilt[q_idx, kv_idx]

    def fn() -> torch.Tensor:
        mask = mask_mod if per_call else stale
        return agv.reference_output(_SMALL, *qkv, None, mask)

    def write(values: dict[str, torch.Tensor]) -> None:
        for key, table in held.items():
            table.copy_(values[key])

    return fn, qkv, write, held


def test_the_table_check_fails_a_mask_that_was_built_before_the_call() -> None:
    benchmark = _SMALL_TABLES.make(CPU)
    fn, qkv, write, held = _prepared(per_call=True)
    check = harness._table_check(_SMALL, _SMALL_TABLES, fn, qkv, write)
    assert check["status"] == "PASS" and check["restored"] == "PASS"
    assert check["elements_beyond_tolerance"] == 0
    assert check["elements"] == qkv[0].numel()
    moved = check["reference_elements_beyond_tolerance"]
    assert 0 < moved <= check["reference_elements_changed"]
    assert check["restored_max_abs_diff"] < harness._tolerance(_SMALL)
    assert check["tables_changed"] == "is_global rolled by 40 positions"
    # The benchmark's values are back in the tables the impl holds.
    assert torch.equal(held["is_global"], benchmark["is_global"])

    fn, qkv, write, held = _prepared(per_call=False)
    check = harness._table_check(_SMALL, _SMALL_TABLES, fn, qkv, write)
    assert check["status"] == "FAIL" and check["restored"] == "PASS"
    assert 0 < check["elements_beyond_tolerance"] <= check["elements"]
    assert check["max_abs_diff"] >= harness._tolerance(_SMALL)
    assert torch.equal(held["is_global"], benchmark["is_global"])


def test_the_table_check_is_an_error_where_it_can_show_nothing() -> None:
    calls = []

    def counted(fn: Callable[[], torch.Tensor]) -> Callable[[], torch.Tensor]:
        def call() -> torch.Tensor:
            calls.append(1)
            return fn()

        return call

    # Other tables that give the same reference decide nothing.
    same = dataclasses.replace(_SMALL_TABLES, other=lambda t: {})
    fn, qkv, write, _ = _prepared(per_call=False)
    check = harness._table_check(_SMALL, same, counted(fn), qkv, write)
    assert check["status"] == "ERROR" and "within the tolerance" in check["error"]
    assert check["reference_elements_changed"] == 0 and "restored" not in check

    # Nor do other tables that move the reference by less than the judge's
    # tolerance: a call that never read the tables again would pass. Here
    # every score is 0 and the values are near 1, so that an output is the
    # mean of the visible values, near 1 whatever the mask.
    q, k, v = agv.make_qkv(_SMALL, CPU, seed=0)
    near = (torch.zeros_like(q), k, 1 + v / 128)
    fn, qkv, write, _ = _prepared(per_call=False, qkv=near)
    check = harness._table_check(_SMALL, _SMALL_TABLES, counted(fn), qkv, write)
    assert check["status"] == "ERROR" and "within the tolerance" in check["error"]
    assert check["reference_elements_changed"] > 0
    assert check["reference_elements_beyond_tolerance"] == 0
    assert "restored" not in check and not calls

    # A call that raises on the other tables: an error of the check, with
    # the benchmark's tables back in place and the call judged on them.
    fn, qkv, write, held = _prepared(per_call=True)
    benchmark = held["is_global"].clone()

    def raising() -> torch.Tensor:
        if not torch.equal(held["is_global"], benchmark):
            raise RuntimeError("index out of range")
        return fn()

    check = harness._table_check(_SMALL, _SMALL_TABLES, raising, qkv, write)
    assert check["status"] == "ERROR" and check["restored"] == "PASS"
    assert check["error"] == "RuntimeError: index out of range"
    assert "max_abs_diff" not in check
    assert torch.equal(held["is_global"], benchmark)


def _run_small(
    monkeypatch: pytest.MonkeyPatch,
    fn: Callable[[], torch.Tensor],
    qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    write: Callable[[dict[str, torch.Tensor]], None],
    table_check: str = "on",
) -> dict[str, Any]:
    """``harness._run_impl`` of a stand-in impl of ``_SMALL`` on the CPU: the
    row's fields that it decides, and the timed call's output as ``stats``."""
    # _SMALL has the name of global-sw: its own tables are the benchmark's.
    monkeypatch.setitem(agv.MASK_TABLES, _SMALL.name, _SMALL_TABLES)
    monkeypatch.setattr(
        harness, "_bench_helpers", lambda: (lambda call, **kwargs: call(), None)
    )

    def result(
        args: object, variant: object, stats: object, **row: object
    ) -> dict[str, Any]:
        return {
            "stats": stats,
            "accuracy": row["accuracy"],
            "max_abs_diff": row["max_abs_diff"],
        }

    monkeypatch.setattr(harness, "_result", result)
    args = argparse.Namespace(
        skip_correctness=0,
        table_check=table_check,
        num_runs=1,
        warmup_ms=1,
        rep_ms=1,
        cooldown_temp=0.0,
    )
    return harness._run_impl(args, _SMALL, fn, qkv, write_tables=write)


def test_a_failing_table_check_does_not_stop_the_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fn, qkv, write, _ = _prepared(per_call=False)
    row = _run_small(monkeypatch, fn, qkv, write)
    assert row["accuracy"] == "PASS" and row["table_check"]["status"] == "FAIL"
    assert torch.equal(row["stats"], fn())
    # Without the check, and with the checks alone.
    row = _run_small(monkeypatch, fn, qkv, write, table_check="off")
    assert row["accuracy"] == "PASS" and "table_check" not in row
    assert row["stats"] is not None
    row = _run_small(monkeypatch, fn, qkv, write, table_check="only")
    assert row["table_check"]["status"] == "FAIL" and row["stats"] is None


def test_the_row_has_the_verdict_on_the_tables_written_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An impl that follows the first tables written into the ones it holds
    # and keeps their mask from then on: right on the other tables, wrong
    # on the benchmark's when they are back, which is how it is timed.
    fn, qkv, write, held = _prepared(per_call=True)
    benchmark = held["is_global"].clone()
    latched: list[torch.Tensor] = []

    def sticky() -> torch.Tensor:
        if not latched and not torch.equal(held["is_global"], benchmark):
            latched.append(held["is_global"].clone())
        if not latched:
            return fn()
        mask = agv.make_global_sliding_window(4, latched[0])
        return agv.reference_output(_SMALL, *qkv, None, mask)

    row = _run_small(monkeypatch, sticky, qkv, write)
    check = row["table_check"]
    assert check["status"] == "PASS" and check["restored"] == "FAIL"
    assert row["accuracy"] == "FAIL"
    assert row["max_abs_diff"] == check["restored_max_abs_diff"]
    assert row["max_abs_diff"] >= harness._tolerance(_SMALL)
    marked = harness._marked({"variant": "document", "impl": "helion-cute", **row})
    (note,) = marked["notes"]
    assert "once the table check had written them back" in note

    # A call that is wrong on the benchmark's tables has nothing to show in
    # the table check: it is not run, and the row says no more than FAIL.
    row = _run_small(monkeypatch, lambda: fn() + 1, qkv, write)
    assert row["accuracy"] == "FAIL" and "table_check" not in row


def test_a_row_says_where_the_table_check_and_the_record_disagree(
    capsys: pytest.CaptureFixture[str],
) -> None:
    listed = harness.excluded_baselines()["document"]["flex-triton"]

    def row(impl: str, status: str | None, variant: str = "document") -> dict[str, Any]:
        result: dict[str, Any] = {"variant": variant, "impl": impl, "accuracy": "PASS"}
        if status is not None:
            result["table_check"] = {"status": status}
        return harness._marked(result)

    # As the record has it: the prebuilt flex fails and is listed, the
    # general one and the Helion kernels pass and are not.
    assert row("flex-triton", "FAIL") == {
        "variant": "document",
        "impl": "flex-triton",
        "accuracy": "PASS",
        "table_check": {"status": "FAIL"},
        "excluded": listed,
    }
    for impl in ("flex-triton-general", "helion-cute", "helion-triton"):
        marked = row(impl, "PASS")
        assert "excluded" not in marked and "notes" not in marked
    # Listed without a check (--table-check off): marked all the same.
    assert row("flex-triton-ma", None)["excluded"]["class"] == listed["class"]
    assert "excluded" not in row("flex-triton", None, variant="alibi")
    assert capsys.readouterr().out == ""
    # An unlisted baseline that fails, a Helion kernel that fails, and a
    # listed baseline that passes.
    (note,) = row("flex-cute", "FAIL")["notes"]
    assert "not in excluded_baselines.json" in note
    (note,) = row("helion-cute", "FAIL")["notes"]
    assert "the Helion kernel is wrong on other values of its table" in note
    marked = row("flex-triton", "PASS")
    assert marked["excluded"] == listed and "although" in marked["notes"][0]
    # A check that ended in an error decided nothing, listed or not.
    for impl in ("flex-triton", "flex-triton-general"):
        result = {
            "variant": "document",
            "impl": impl,
            "accuracy": "PASS",
            "table_check": {"status": "ERROR", "error": "RuntimeError: boom"},
        }
        (note,) = harness._marked(result)["notes"]
        assert note == "the table check ended in an error: RuntimeError: boom"
    out = capsys.readouterr().out
    assert out.count("WARNING: document / ") == 5


def test_the_row_of_a_child_that_failed_carries_the_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # --impl all writes this row for a child that exited without one.
    monkeypatch.setattr(
        harness.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 3),
    )
    args = argparse.Namespace(
        json=str(tmp_path / "rows.jsonl"),
        num_runs=1,
        warmup_ms=1,
        rep_ms=1,
        cooldown_temp=0.0,
        seed=0,
        force_autotune=0,
        skip_correctness=0,
        table_check="on",
        config=None,
        save_config=None,
    )
    row = harness._spawn(args, "document", "flex-triton")
    assert row == {
        "variant": "document",
        "impl": "flex-triton",
        "accuracy": "ERROR",
        "skip_reason": "subprocess exit 3",
        "excluded": harness.excluded_baselines()["document"]["flex-triton"],
    }
    assert "excluded" not in harness._spawn(args, "document", "flex-triton-general")


@pytest.mark.parametrize(
    "flags",
    [
        ["--skip-correctness", "1"],
        ["--force-autotune", "1"],
        ["--save-config", "configs"],
    ],
)
def test_table_check_only_refuses_what_it_does_not_do(
    flags: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["harness", "--variant", "document", "--impl", "helion-cute"]
    monkeypatch.setattr(sys, "argv", [*argv, "--table-check", "only", *flags])
    with pytest.raises(SystemExit):
        harness.main()
    assert f"without Helion's search: drop {flags[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("impl", ["flex-triton", "flex-triton-ma"])
def test_a_general_flex_impl_builds_its_block_mask_in_every_call(
    impl: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The wiring of harness._flex_call with stand-ins: a builder that returns
    # the mask of the tables' values at its call, and a compiled
    # flex_attention that returns the BlockMask it was called with.
    built: list[torch.Tensor] = []
    modes: list[str | None] = []

    def block_mask_builder(
        variant: Any, device: torch.device
    ) -> Callable[[Callable[..., torch.Tensor]], torch.Tensor]:
        def build(mask_mod: Callable[..., torch.Tensor]) -> torch.Tensor:
            built.append(_mask(mask_mod, variant))
            return built[-1]

        return build

    def compiled(function: object, *, fullgraph: bool, mode: str | None) -> object:
        modes.append(mode)
        return lambda q, k, v, *, block_mask, **kwargs: block_mask

    monkeypatch.setattr(agv, "block_mask_builder", block_mask_builder)
    monkeypatch.setattr(torch, "compile", compiled)
    # _SMALL has the name of global-sw: its own tables are the benchmark's.
    monkeypatch.setitem(agv.MASK_TABLES, _SMALL.name, _SMALL_TABLES)
    benchmark = _SMALL_TABLES.make(CPU)
    other = {**benchmark, **_SMALL_TABLES.other(benchmark)}
    masks = [
        _mask(_SMALL_TABLES.mask_mod(values), _SMALL) for values in (benchmark, other)
    ]
    assert not torch.equal(*masks)

    fn, qkv, write, notes, mask = harness._flex_call(impl, _SMALL, CPU)
    assert mask == "prebuilt"
    assert len(built) == 1 and torch.equal(fn(), masks[0]) and len(built) == 1
    write(other)
    # Prebuilt: the BlockMask of the values the tables held before the call.
    assert torch.equal(fn(), masks[0]) and len(built) == 1
    assert "BlockMask built in the timed call from the mask tables" not in notes

    built.clear()
    fn, qkv, write, notes, mask = harness._flex_call(
        impl + harness.GENERAL_SUFFIX, _SMALL, CPU, seed=3
    )
    assert mask == "per-call"
    assert not built and torch.equal(fn(), masks[0]) and len(built) == 1
    write(other)
    assert torch.equal(fn(), masks[1]) and len(built) == 2
    write(benchmark)
    assert torch.equal(fn(), masks[0]) and len(built) == 3
    assert "BlockMask built in the timed call from the mask tables" in notes
    for tensor, like in zip(qkv, agv.make_qkv(_SMALL, CPU, seed=3), strict=True):
        assert torch.equal(tensor, like)
    ma = "max-autotune-no-cudagraphs" if impl == "flex-triton-ma" else None
    assert modes == [ma, ma]
    # A variant without a mask has none to name.
    plain = dataclasses.replace(
        agv.VARIANTS["sigmoid-act"], b=1, hq=2, hkv=2, m=96, n=96
    )
    fn, *_, mask = harness._flex_call(impl, plain, CPU)
    assert mask is None and fn() is None and not built[3:]


@pytest.mark.parametrize("impl", ["helion-cute", "flex-triton", "sdpa", "fa4"])
def test_the_inputs_are_those_of_the_seed(
    impl: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The row records --seed as input_seed: every impl makes its inputs
    # from it.
    seeds = []

    class Made(Exception):
        pass

    def make_qkv(variant: object, device: object, seed: int = 0) -> None:
        seeds.append(seed)
        raise Made

    monkeypatch.setattr(agv, "make_qkv", make_qkv)
    monkeypatch.setenv("HELION_BACKEND", "cute")
    fa4 = SimpleNamespace(_import_fa4=lambda: None)
    monkeypatch.setitem(sys.modules, "compare_attention_backends", fa4)
    args = argparse.Namespace(variant="gqa-causal", impl=impl, seed=7)
    with pytest.raises(Made):
        harness._run_single(args)
    assert seeds == [7]


def test_one_impl_runs_on_every_variant(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spawned = []

    def spawn(args: object, variant: str, impl: str) -> dict[str, Any]:
        spawned.append((variant, impl))
        return {"variant": variant, "impl": impl, "accuracy": "SKIP"}

    monkeypatch.setattr(harness, "_spawn", spawn)
    argv = ["harness", "--impl", "flex-triton-general", "--table-check", "only"]
    for variant in (["--variant", "all"], []):
        spawned.clear()
        monkeypatch.setattr(sys, "argv", [*argv, *variant])
        harness.main()
        assert spawned == [(name, "flex-triton-general") for name in agv.VARIANTS]
    assert capsys.readouterr().out.count("acc=SKIP") == 2 * len(agv.VARIANTS)
    monkeypatch.setattr(sys, "argv", ["harness", "--variant", "all"])
    with pytest.raises(SystemExit):
        harness.main()
    assert "--impl or --impls required" in capsys.readouterr().err

    # Every child is given --save-config: with more than one of them it
    # has to be a directory, in which each writes a file of its own.
    several = (
        ["--variant", "all", "--impl", "helion-cute"],
        ["--variant", "alibi", "--impl", "all"],
        ["--variant", "alibi", "--impls", "helion-cute,helion-triton"],
    )
    for run in several:
        spawned.clear()
        winner = str(tmp_path / "winner.json")
        monkeypatch.setattr(sys, "argv", ["harness", *run, "--save-config", winner])
        with pytest.raises(SystemExit):
            harness.main()
        assert "must be an existing directory" in capsys.readouterr().err
        assert not spawned
        directory = str(tmp_path)
        monkeypatch.setattr(sys, "argv", ["harness", *run, "--save-config", directory])
        harness.main()
        assert len(spawned) > 1
    spawned.clear()
    one = ["--variant", "alibi", "--impls", "helion-cute", "--save-config", winner]
    monkeypatch.setattr(sys, "argv", ["harness", *one])
    harness.main()
    assert spawned == [("alibi", "helion-cute")]


def test_a_block_mask_built_in_the_call_follows_the_tables() -> None:
    # The builder is compiled once; the BlockMask it returns is of the values
    # the tables hold at that call. One built before a write keeps the
    # blocks of the old values: what the timed call of a prebuilt BlockMask
    # is specialised to.
    variant = dataclasses.replace(_SMALL, m=256, n=256)
    held = {"is_global": torch.zeros(256, dtype=torch.bool)}
    held["is_global"][:6] = True
    mask_mod = agv.make_global_sliding_window(4, held["is_global"])
    build = agv.block_mask_builder(variant, CPU, block_size=32)
    before = build(mask_mod).to_dense()  # type: ignore[attr-defined]
    held["is_global"].copy_(torch.roll(held["is_global"], 100))
    after = build(mask_mod).to_dense()  # type: ignore[attr-defined]
    assert not torch.equal(before, after)
    # Blocks that hold a global token are computed in every row.
    rolled = torch.zeros(8, dtype=torch.bool)
    rolled[3] = True
    assert after[0, 0][:, rolled].all() and not before[0, 0][7, rolled].any()
