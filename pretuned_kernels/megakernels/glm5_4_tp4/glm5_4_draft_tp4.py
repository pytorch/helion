# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) MTP draft input and LM head at TP4 for 1-8 requests: GLM-5.3's
``glm5_3_draft_eh_tp4`` (the embedding row from the replicated table, enorm / hnorm,
the column-parallel eh_proj, its gather and the decoder's input RMSNorm) and GLM-5.3
Flash's ``mtp_lm_head_tp4`` (the vocab-parallel LM head GEMV, the logits' all-gather
when the step needs them, the greedy argmax across the ranks and the draft step's
position advance) at the GLM-5.4 draft's windows:

- eh: a draft decode step's B rows (one a request) and a draft extend's 6B rows;
- LM head: B rows (a decode step's, and the draft extend's ``select_index`` rows) and
  the verify windows' 6B rows.

GLM-5.4's draft has GLM-5.3's dims (hidden 6144, vocab 154880, BF16 eh_proj and LM
head): the kernels as they are. ``correctness_check()`` compares the eh with
``glm5_3_tp4._setup.eh_reference`` (and a second launch bitwise, the ranks' bits
equal) and the LM head with FP64 (``_setup.check_greedy``, with a tie-heavy grid; the
greedy tokens again without the logits, into a strided column, with the positions
advanced); ``main()`` runs it, then times both with cold weights (eh: ``LAYERS``
weight copies back to back in one CUDA graph; LM head: paired warm / cold-L2 medians
against the stock path)::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_draft_tp4.py [--check]

``EH_ROWS`` / ``LM_ROWS`` (comma lists) override the windows.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import benchmark as paired_timing
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import mtp_lm_head_tp4 as lm_mod
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_draft_eh_tp4 as eh_mod
from pretuned_kernels.megakernels.glm5_3_tp4._setup import HIDDEN
from pretuned_kernels.megakernels.glm5_3_tp4._setup import VOCAB
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist


def _rows(name: str, default: str) -> tuple[int, ...]:
    return tuple(int(t) for t in os.environ.get(name, default).split(",") if t.strip())


# Draft decode steps (B rows) and draft extends (6B rows) of 1-8 requests; the LM head
# also at verify windows (6B rows).
EH_ROWS = _rows("EH_ROWS", "1,2,4,8,6,12,24,48")
LM_ROWS = _rows("LM_ROWS", "1,2,4,8,6,18,24,36,48")


def _eh_check(group, verbose: bool) -> bool:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    w = glm53.eh_weights(device)
    ok = True
    for tokens in EH_ROWS:
        sym = symmetric_partials(tokens, HIDDEN // world, group.group_name, device)
        ids, prev = glm53.eh_inputs(tokens, device, 1)
        args = eh_mod._args(ids, prev, w, rank, sym[0], group.group_name)
        out, res = eh_mod.compile_kernel(args)(*args)
        torch.cuda.synchronize()
        ref_out, ref_res = glm53.eh_reference(ids, prev, w)
        rows = []
        ok &= report(rows, "residual (eh out)", res, ref_res, 1e-2)
        ok &= report(rows, "normed output", out, ref_out, 1e-2)
        args = eh_mod._args(ids, prev, w, rank, sym[1], group.group_name)
        again = eh_mod.compile_kernel(args)(*args)
        same = torch.equal(again[0], out) and torch.equal(again[1], res)
        peers = [torch.empty_like(res) for _ in range(world)]
        dist.all_gather(peers, res, group=group)
        agree = all(torch.equal(p, res) for p in peers)
        rows += [
            f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}",
            f"  {'ranks agree':<22} {'bitwise' if agree else 'DIFFER  <-- FAIL'}",
        ]
        ok &= same and agree
        if verbose or not ok:
            say(f"rank{rank} eh T={tokens}\n" + "\n".join(rows))
    return ok


def _lm_check(group, verbose: bool) -> bool:
    rank, world = group.rank(), group.size()
    failures = []
    for tokens in LM_ROWS:
        ws = lm_mod.make_workspaces(tokens, group.group_name, world)
        for seed, ties in ((21, False), (23, True)):
            hidden, weight = glm53.lm_head_inputs(seed, rank, tokens, ties)
            out = torch.full((tokens, VOCAB), float("nan"), device="cuda")
            ws.need_logits.fill_(1)
            lm_mod.launch(hidden, weight, ws, out, group.group_name, rank, world)
            got = glm53.check_greedy(out, hidden, weight, ws.greedy_ids, group, ties)
            greedy = ws.greedy_ids.clone()
            ws.need_logits.fill_(0)
            ws.greedy_ids.fill_(-1)
            lm_mod.launch(hidden, weight, ws, out, group.group_name, rank, world)
            if not torch.equal(ws.greedy_ids, greedy):
                got.append("greedy-only call: tokens differ")
            # the draft fold's form: the tokens into a column of the round's draft
            # tokens (a strided view), the positions advanced in the kernel
            cols = torch.full((tokens, 6), -1, dtype=torch.int64, device="cuda")
            pos = torch.arange(tokens, dtype=torch.int64, device="cuda") + 100
            lm_mod.launch(
                hidden, weight, ws, out, group.group_name, rank, world, pos, cols[:, 2]
            )
            if not torch.equal(cols[:, 2], greedy) or int((cols != -1).sum()) != tokens:
                got.append("ids_out column: tokens differ")
            if not torch.equal(pos, torch.arange(tokens, device="cuda") + 101):
                got.append("positions not advanced by one")
            ws.need_logits.fill_(1)
            failures += [f"T={tokens} seed {seed}: {f}" for f in got]
            if verbose and rank == 0:
                say(
                    f"rank0 lm head T={tokens} seed {seed}: {'; '.join(got) or 'passed'}"
                )
    if failures:
        say(f"rank{rank} lm head: " + "; ".join(failures))
    return not failures


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    ok = _eh_check(group, verbose)
    ok &= _lm_check(group, verbose)
    verdict(ok, group, "glm5_4_draft_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    reps = int(os.environ.get("REPS", "4"))
    results = {}
    weights = [glm53.eh_weights(device, seed=10 + i) for i in range(layers)]
    for tokens in EH_ROWS:
        ids, prev = glm53.eh_inputs(tokens, device)
        sym = symmetric_partials(tokens, HIDDEN // world, group.group_name, device)
        args = [
            eh_mod._args(ids, prev, w, rank, sym[i % 2], group.group_name)
            for i, w in enumerate(weights)
        ]

        def step(args=args) -> None:
            for a in args:
                eh_mod.compile_kernel(a)(*a)

        median, minimum = graph_time(step, layers, reps)
        stocks = [eh_mod._stock_step(ids, prev, w, group) for w in weights]

        def stock_step(stocks=stocks) -> None:
            for s in stocks:
                s()

        stock_median, _ = graph_time(stock_step, layers, reps)
        if verbose and rank == 0:
            say(
                f"eh T={tokens}: helion us/launch med {median:.2f} min {minimum:.2f} | "
                f"stock chain (torch) med {stock_median:.2f}"
            )
        results[("eh", tokens)] = (median, stock_median)
    del weights
    for tokens in LM_ROWS:
        hidden, weight = glm53.lm_head_inputs(31, rank, tokens)
        ws = lm_mod.make_workspaces(tokens, group.group_name, world)
        out = torch.empty(tokens, VOCAB, device="cuda")
        for need in (1, 0):

            def helion_call(hidden=hidden, weight=weight, ws=ws, out=out):
                return lm_mod.launch(
                    hidden, weight, ws, out, group.group_name, rank, world
                )

            def validate(name, logits, hidden=hidden, weight=weight, ws=ws, need=need):
                if name == "helion":
                    failures = glm53.check_greedy(
                        logits if need else None,
                        hidden,
                        weight,
                        ws.greedy_ids,
                        group,
                        False,
                    )
                    verdict(not failures, group, "glm5_4_draft_tp4 lm head")

            ws.need_logits.fill_(need)
            timing = paired_timing(
                {
                    "helion": helion_call,
                    "stock": glm53.stock_lm_head(hidden, weight, group),
                },
                validate=validate,
            )
            results[("lm", tokens, need)] = timing
            if verbose and rank == 0:
                h, s = timing["helion"], timing["stock"]
                say(
                    f"lm head T={tokens} logits={'on ' if need else 'off'}: helion "
                    f"{h[0]:7.2f} warm {h[1]:7.2f} cold | stock {s[0]:7.2f} warm {s[1]:7.2f} cold"
                )
        ws.need_logits.fill_(1)
    return results


@torch.inference_mode()
def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    return run_main(
        "glm5_4_draft_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
