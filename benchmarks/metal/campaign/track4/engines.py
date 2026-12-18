"""One engine run of Track 4, in a process of its own:

  python -m benchmarks.metal.campaign.track4.engines ENGINE PHASE CHECKPOINT OUT --text PATH
      [--reps N] [--reference PATH] [--dense PATH]

ENGINE and PHASE:

- ``helion`` (Transformers + Helion): ``tune`` (the hub's runtime autotune over every shape the
  measurements reach), ``time`` (the measurements) or ``check`` (its log probabilities over the
  check's windows, on both paths, against ``--reference`` and ``--dense``);
- ``stock`` (stock Transformers, the baseline: nothing helionized, the pinned Hub kernels):
  ``time``;
- ``dense`` (the dense fp32 reference: the checkpoint in Transformers with every quantized
  linear and embedding unpacked to float32 and computed in float32, one batched forward per
  window): ``dense``;
- ``llamacpp`` and ``mlxlm`` (the reference engines): ``time`` or ``reference`` (their log
  probabilities over the check's windows, on both paths; mlx-lm's also with its model cast to
  float32, one token per call, which checks the model's definition apart from its precision).

The check's two paths (``PATHS``), the same in every engine: ``prefill``, one forward over each
window, keeping the logits of the scored positions (llama-perplexity with a batch and micro-batch
of one window; mlx-lm's model called on the window; Transformers' forward with
``logits_to_keep``); and ``decode``, every token of the window one per step through the KV
cache (llama-perplexity with one-token micro-batches, checked against a run of one-token batches;
mlx-lm's and Transformers' forwards of one token).

The result is one JSON file, ``OUT``; a phase that writes log probabilities puts them beside it.

The measurements (``pins.MEASUREMENTS``) are llama-bench's, with the same definitions in every
engine, batch 1, in this order (``blocks``: a cooldown before each decode mode, before the verify
sizes together and before prefill):

- decode: 128 one-token steps from an empty cache, in two modes (``pins.MODES``): ``synced``,
  each step synchronized before the next starts, as llama-bench's ``tg`` test does (which feeds
  a random token each step; the Python engines feed their greedy token); and ``own loop``, the
  engine's own generation loop over 128 steps from the same token: Transformers' ``generate``,
  mlx-lm's ``stream_generate`` (end-of-sequence tokens ignored, as ``mlx_lm.benchmark`` does),
  llama-bench's ``tg`` (llama.cpp's own loop is the synced one);
- verify: one synchronized forward over T new tokens against a cache of ``depth`` tokens filled
  untimed (``FILL_CHUNK`` tokens at a time), computing the logits of its last position:
  llama-bench's ``pp`` test at a depth (outputs the last token's alone); Transformers' forward
  with ``logits_to_keep=1``; mlx-lm's model call evaluated for the last position (its head runs
  over all T rows);
- prefill: the engine's own processing of a prompt of N tokens into an empty cache, computing the
  logits of its last position only: one llama-bench ``pp`` test; Transformers' forward with
  ``logits_to_keep=1`` (as ``generate`` runs it); mlx-lm's own prompt loop (chunks of 2048
  tokens that only fill the cache, then the last token).
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import IO
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Iterator
from typing import cast

import numpy as np

from . import monitor
from . import pins

if TYPE_CHECKING:
    import torch
    from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
        GgufEmbedding,
    )
    from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
        GgufLinear,
    )
    from transformers.integrations.metal_quantization import (  # pyrefly: ignore[missing-import]
        MetalLinear,
    )

# Cached tokens are filled in chunks of this many, as llama-bench's prompt batches (its
# default -b) and mlx-lm's prompt loop (its prefill_step_size) do.
FILL_CHUNK = 2048
# A prefill-only run's clock-up burst: matmuls of one float16 matrix this many rows square, the
# GPU probe's (``probe.py``).
BURST_N = 4096
# The clock-up burst's end, whose mean P-state the engine reads itself (IOReport, around this
# last part of the burst alone): the clock-up's end that a prefill-only run's post-check
# judges, untouched by the prompt after it.
BURST_END_S = 0.25
# The check's parts, Helion against the dense fp32 reference's forward over the same tokens,
# on the paths the timing takes: ``short`` decodes ``steps`` tokens one at a time after filling
# ``depth`` (the timed decode's paths); ``verify`` fills ``depth`` and runs, for each of ``sizes``
# new tokens, one forward keeping every position's logits and one keeping the last position's as
# the timed verify does (its linears of 1, 4 and 16 rows, its attention over a cache in the
# cached-length bucket past 1024, the last layer's pruning, and the configs the tune phase picked).
PARTS: dict[str, dict[str, Any]] = {
    "short": {"depth": 1, "steps": 128},
    "verify": {"depth": 1024, "steps": 16, "sizes": [1, 4, 16]},
}
PATHS = ("prefill", "decode")
# llama.cpp's decode path (one-token micro-batches of a window's batch) against a run of
# one-token batches over the first window: their stored log probabilities may differ by at
# most this many nats (the file rounds them to 16 nats / 65535).
STEPPED_TOLERANCE = 1e-3
# The largest |input| a quantized linear may receive in its calls of more than 16 rows in the check
# where its operands are float16: a model computed in float16 (an mlx checkpoint whose scales are
# stored in float16, which mlx-lm computes in float16 too), or a GGUF model on a hub whose GGUF
# linears follow llama.cpp's matrix-matrix contract and round float32 activations to float16 there
# (``pins.HUB_GGUF_FLOAT16``; HELION_HUB_GGUF_PRECISION=llamacpp in transformers-helion-kernels-hub
# 450e778 and later), where llama.cpp's M5 matrix kernel truncates them to a 10-bit mantissa
# within float32's range.  float16's largest finite value is 65504: an input of about half of it
# or more fails the checkpoint's rows.  A non-finite input fails them whatever the operands.
LINEAR_INPUT_LIMIT = 3e4


class InputPeaks:
    """The largest |input| of each of ``modules`` over the calls of more than 16 rows in the
    blocks run under ``watch()`` (a forward pre-hook on each module while a block runs; a NaN or an
    infinity counts as infinite; the maxima stay on the device until ``result()``)."""

    def __init__(self, modules: list[tuple[str, torch.nn.Module]]) -> None:
        self.modules = modules
        self.peaks: dict[str, torch.Tensor] = {}

    @contextlib.contextmanager
    def watch(self) -> Iterator[None]:
        import torch

        def hook(name: str) -> Callable[..., None]:
            def pre(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
                x = args[0]
                if x.numel() <= 16 * x.shape[-1]:
                    return  # 16 rows or fewer: float32 operands
                m = torch.nan_to_num(
                    x.detach().abs().amax().float(),
                    nan=float("inf"),
                    posinf=float("inf"),
                )
                old = self.peaks.get(name)
                self.peaks[name] = m if old is None else torch.maximum(old, m)

            return pre

        handles = [m.register_forward_pre_hook(hook(name)) for name, m in self.modules]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def result(self) -> dict[str, Any]:
        """The largest input (``max``), the ``module`` that received it, and how many of the
        modules ran a call of more than 16 rows under ``watch()`` (``seen``) of how many there
        are (``total``)."""
        values = {name: float(v) for name, v in self.peaks.items()}
        top = max(values, key=values.__getitem__) if values else None
        return {
            "max": values[top] if top is not None else None,
            "module": top,
            "seen": len(values),
            "total": len(self.modules),
        }


def float16_operands(checkpoint: pins.Checkpoint, dtype: str) -> bool:
    """Whether the checkpoint's packed linears multiply float16 operands in their calls of more
    than 16 rows (``LINEAR_INPUT_LIMIT``): a model computed in float16 (``dtype``, as torch
    names it), or a GGUF model on a hub whose GGUF linears round their activations to float16
    there by default (``pins.HUB_GGUF_FLOAT16``; the engines run the hub's defaults:
    ``campaign.engine_env``)."""
    return dtype == "torch.float16" or (
        checkpoint.panel == "gguf" and pins.HUB_GGUF_FLOAT16
    )


def linear_inputs_record(
    prefill: InputPeaks, fills: InputPeaks, float16: bool
) -> dict[str, Any]:
    """The check's record of its linears' inputs: the largest over the prefill path's forward and
    the decode parts' fills, the module that received it, and the prefill path's coverage
    (``seen`` of ``total``), with the limit and whether it applies (``float16``: the operands
    are float16).  A NaN or an infinity is recorded as ``finite`` false with ``max`` None (the
    record stays JSON numbers)."""
    record = {**prefill.result(), "limit": LINEAR_INPUT_LIMIT, "float16": float16}
    other = fills.result()
    if other["max"] is not None and (
        record["max"] is None or other["max"] > record["max"]
    ):
        record.update(max=other["max"], module=other["module"])
    finite = record["max"] is None or math.isfinite(record["max"])
    record.update(finite=finite, max=record["max"] if finite else None)
    return record


def text_ids(encode: Callable[[str], list[int]], text: Path, n: int) -> list[int]:
    """The first ``n`` token ids of the check's text, as the engine's tokenizer reads it."""
    ids = encode(text.read_text())
    assert len(ids) >= n, f"the text holds {len(ids)} tokens, fewer than {n}"
    return ids[:n]


def summarize_reps(seconds: list[float], tokens: int) -> dict[str, Any]:
    """Timed repetitions of one measurement -> tokens per second (median) and the spread."""
    tps = [tokens / s for s in seconds]
    return {
        "seconds": seconds,
        "tokens": tokens,
        "tps": tps,
        "tps_median": statistics.median(tps),
        "ms_median": 1e3 * statistics.median(seconds),
    }


def key(m: pins.Measurement, mode: str | None = None) -> str:
    """A measurement's key in a record: the label, and the mode of a decode ("tg128|synced")."""
    return f"{m['label']}|{mode}" if m["phase"] == "decode" else m["label"]


def chunk_inputs(tokens: list[int], bos: int | None) -> list[list[int]]:
    """llama-perplexity's chunks of the check's tokens: ``n_ctx`` tokens each, the first one
    replaced by BOS when the model adds one."""
    n_ctx, n_chunks = pins.TEXT["n_ctx"], pins.TEXT["chunks"]
    out = []
    for c in range(n_chunks):
        chunk = list(tokens[c * n_ctx : (c + 1) * n_ctx])
        assert len(chunk) == n_ctx, "the check's text is too short"
        if bos is not None:
            chunk[0] = bos
        out.append(chunk)
    return out


def chunks_digest(chunks: list[list[int]]) -> str:
    """What every engine of a check must have run: the SHA-256 of its chunks' token ids."""
    return hashlib.sha256(json.dumps(chunks).encode()).hexdigest()


def scored_rows() -> range:
    """The positions of a chunk whose predictions are compared (llama-perplexity's: the
    second half, but for the last position, which predicts past the chunk)."""
    n_ctx = pins.TEXT["n_ctx"]
    return range(n_ctx // 2, n_ctx - 1)


def unpack_affine(
    words: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int,
    bits: int,
) -> torch.Tensor:
    """mlx's affine quantization unpacked to float32: ``words`` [N, K * bits / 32] uint32, the
    codes of each word from its low bits up; value = code * scale + bias per group."""
    import torch

    w = words.view(torch.int32)
    shifts = torch.arange(0, 32, bits, device=w.device, dtype=torch.int32)
    codes = (w.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    n = codes.shape[0]
    codes = codes.reshape(n, -1, group_size).float()
    return (codes * scales.float()[..., None] + biases.float()[..., None]).reshape(
        n, -1
    )


# ------------------------------------------------------------------- Transformers + Helion
class Transformers:
    """The checkpoint in Transformers 5.27: GGUF files through its packed path with the hub's
    ``gguf_archs`` (float32, as transformers loads GGUF; ``gguf_archs.complete`` adds what
    transformers' GGUF loading drops: the file's RoPE frequency factors and linear RoPE scaling,
    as llama.cpp applies them, and a tied LM head packed), mlx 4-bit checkpoints with the hub's
    ``load_mlx`` in ``dtype`` (by default load_mlx's: the dtype the checkpoint stores its scales
    in, which mlx-lm computes in), from the pinned snapshot's directory (no Hub lookup)."""

    def __init__(
        self,
        checkpoint: pins.Checkpoint,
        dtype: torch.dtype | None = None,
        attn_implementation: str | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.c = checkpoint
        # Per decode, a function reading back its first greedy tokens (``decoded``).
        self.decoded: list[Callable[[], list[int]]] = []
        # The long-forward rule of the measurement running (``measure``; None outside one).
        self.pacing: Pacing | None = None
        root = pins.checkpoint_dir(checkpoint)
        assert root is not None, f"{checkpoint.repo} is not downloaded"
        t0 = time.time()
        if checkpoint.panel == "gguf":
            from transformers import (  # pyrefly: ignore[missing-import]
                AutoModelForCausalLM,
            )
            from transformers import AutoTokenizer  # pyrefly: ignore[missing-import]
            from transformers_helion_kernels_hub import (  # pyrefly: ignore[missing-import]
                gguf_archs,
            )

            self.stand_in = gguf_archs.register()
            file = checkpoint.gguf_file
            self.tok: Any = AutoTokenizer.from_pretrained(str(root), gguf_file=file)
            # Without attn_implementation, transformers 5.27 sets the ggml-attn Hub kernel for a
            # packed GGUF model.
            kw = (
                {"attn_implementation": attn_implementation}
                if attn_implementation
                else {}
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                str(root), gguf_file=file, device_map="mps", **kw
            )
            self.completed = gguf_archs.complete(self.model, str(root / file))
        else:
            from transformers import AutoTokenizer  # pyrefly: ignore[missing-import]
            from transformers_helion_kernels_hub.mlx_checkpoint import (  # pyrefly: ignore[missing-import]
                load_mlx,
            )

            self.stand_in = False
            self.completed = {}
            self.model, path = load_mlx(str(root), dtype=dtype)
            self.tok = AutoTokenizer.from_pretrained(str(path))
        assert self.tok is not None
        self.model.eval()
        self.load_s = time.time() - t0

    def sync(self) -> None:
        self.torch.mps.synchronize()

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=True)["input_ids"]

    def part_logprobs(self, ids: list[int], depth: int, steps: int) -> np.ndarray:
        """Log probabilities at positions ``depth`` to ``depth + steps - 1`` of one forward
        over ``ids`` [steps, vocabulary]."""
        torch = self.torch
        with torch.inference_mode():
            logits = self.model(
                torch.tensor([ids[: depth + steps]], device="mps"),
                use_cache=False,
                logits_to_keep=steps,
            ).logits[0]
            return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    def logprobs(self, chunks: list[list[int]]) -> np.ndarray:
        """The prefill path: one forward over each chunk through a fresh cache, keeping the
        logits of the scored positions (as llama-perplexity asks for its batch's second half)
        -> log probabilities (float32) [positions, vocabulary]."""
        torch = self.torch
        rows = scored_rows()
        keep = pins.TEXT["n_ctx"] - rows.start
        out = []
        with torch.inference_mode():
            for chunk in chunks:
                logits = self.model(
                    torch.tensor([chunk], device="mps"),
                    use_cache=True,
                    logits_to_keep=keep,
                ).logits[0]
                lp = torch.log_softmax(logits[: len(rows)].float(), dim=-1)
                out.append(lp.cpu())
        return torch.cat(out).numpy()

    @staticmethod
    def _cache_of(out: object) -> object:
        return getattr(out, "past_key_values", None) or getattr(out, "cache", None)

    def prefill(self, ids: list[int]) -> float:
        torch = self.torch
        x = torch.tensor([ids], device="mps")
        with torch.inference_mode():
            before_timed(self.pacing)
            self.sync()
            t0 = time.perf_counter()
            self.model(x, use_cache=True, logits_to_keep=1)
            self.sync()
            elapsed = time.perf_counter() - t0
        forward_took(self.pacing, elapsed)
        return elapsed

    def prefill_at(self, ids: list[int], depth: int) -> float:
        """The timed prefill of ``ids[depth:]`` into a fresh cache that an untimed forward of
        ``ids[:depth]`` filled first, right before it (a prefill-only run's untimed full
        work, its tune step and its activation-range gate: ``measure_prefill_cooled``)."""
        return self.prompt_on(self.fill_context(ids[:depth]), ids[depth:])

    def fill_context(self, ids: list[int]) -> object:
        """A fresh cache that an untimed forward of ``ids`` filled, its work finished (None
        for no ids)."""
        torch = self.torch
        with torch.inference_mode():
            cache = None
            if ids:
                out = self.model(
                    torch.tensor([ids], device="mps"), use_cache=True, logits_to_keep=1
                )
                cache = self._cache_of(out)
            self.sync()
            return cache

    def prompt_on(self, cache: object, ids: list[int]) -> float:
        """The timed forward of ``ids`` on ``cache`` (``fill_context``'s) and the wait for its
        result."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor([ids], device="mps")
            self.sync()
            t0 = time.perf_counter()
            self.model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            self.sync()
            return time.perf_counter() - t0

    def burst_ready(self) -> None:
        """The clock-up burst's matrix (the probe's sizes, ``BURST_N``), made, and one batch
        of its matmuls (first calls), untimed: before the cooldown, so that ``burst`` is
        matmul time alone."""
        torch = self.torch
        with torch.inference_mode():
            self.burst_matrix = torch.randn(
                BURST_N, BURST_N, device="mps", dtype=torch.float16
            )
            for _ in range(4):
                torch.mm(self.burst_matrix, self.burst_matrix)
            self.sync()

    def burst(self, seconds: float) -> list[float]:
        """A prefill-only run's clock-up: dense float16 matmuls of ``burst_ready``'s matrix
        until ``seconds`` have passed, finished at the end; its span (wall clock)."""
        torch = self.torch
        a = self.burst_matrix
        start, t0 = time.time(), time.perf_counter()
        with torch.inference_mode():
            while time.perf_counter() - t0 < seconds:
                for _ in range(4):
                    torch.mm(a, a)
                self.sync()
        return [start, start + time.perf_counter() - t0]

    def decode(self, ids: list[int], depth: int, steps: int) -> float:
        torch = self.torch
        with torch.inference_mode():
            cache = None
            for start in range(0, depth, FILL_CHUNK):
                out = self.model(
                    torch.tensor(
                        [ids[start : min(start + FILL_CHUNK, depth)]], device="mps"
                    ),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = self._cache_of(out)
            nxt = torch.tensor([[ids[depth]]], device="mps")
            picked = []
            self.sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                out = self.model(
                    nxt, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cache = self._cache_of(out)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                picked.append(nxt)
                self.sync()
            elapsed = time.perf_counter() - t0
            kept = picked[: pins.DECODE_TOKENS_KEPT]
            self.decoded.append(lambda: torch.cat(kept).flatten().tolist())
            return elapsed

    def verify(self, ids: list[int], depth: int, tokens: int) -> float:
        """One synchronized forward over ``tokens`` new tokens (the last position's logits)
        against a cache of ``depth`` tokens, filled untimed as ``decode`` fills it.  The same
        forward runs once untimed first, on the filled cache, and the timed one on a copy of the
        cache as the fill left it, so it starts on warm kernels and buffers, as a speculative
        decoder's back-to-back verify steps do."""
        torch = self.torch
        with torch.inference_mode():
            cache = None
            for start in range(0, depth, FILL_CHUNK):
                t0 = time.perf_counter()
                out = self.model(
                    torch.tensor(
                        [ids[start : min(start + FILL_CHUNK, depth)]], device="mps"
                    ),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = self._cache_of(out)
                self.sync()
                forward_took(self.pacing, time.perf_counter() - t0)
            x = torch.tensor([ids[depth : depth + tokens]], device="mps")
            filled = copy.deepcopy(cache)
            # After a long fill the cooldown comes before the untimed forward, so the timed one
            # still follows it warm; a second only if the untimed forward was long itself.
            before_timed(self.pacing)
            t0 = time.perf_counter()
            self.model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            self.sync()
            forward_took(self.pacing, time.perf_counter() - t0)
            before_timed(self.pacing)
            t0 = time.perf_counter()
            self.model(x, past_key_values=filled, use_cache=True, logits_to_keep=1)
            self.sync()
            elapsed = time.perf_counter() - t0
        forward_took(self.pacing, elapsed)
        return elapsed

    def verify_cooled(
        self,
        ids: list[int],
        depth: int,
        sizes: list[int],
        reps: int,
        cool: Callable[[], dict[str, Any] | None] | None,
    ) -> dict[str, Any]:
        """The verify sizes timed cooled (``verify_block``): the cache filled once with
        ``depth`` tokens, as ``decode`` fills it, each size's forward once untimed on a copy of
        it, then ``cool``, then one untimed forward of the first size, then every size's
        ``reps`` timed forwards back to back, each on a fresh copy of the filled cache."""
        torch = self.torch
        with torch.inference_mode():
            cache = None
            for start in range(0, depth, FILL_CHUNK):
                out = self.model(
                    torch.tensor(
                        [ids[start : min(start + FILL_CHUNK, depth)]], device="mps"
                    ),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = self._cache_of(out)
            xs = {
                n: torch.tensor([ids[depth : depth + n]], device="mps") for n in sizes
            }

            def prepare(n: int) -> object:
                filled = copy.deepcopy(cache)
                self.sync()
                return filled

            def run(n: int, filled: object) -> None:
                self.model(
                    xs[n], past_key_values=filled, use_cache=True, logits_to_keep=1
                )
                self.sync()

            return verify_block(prepare, run, None, sizes, reps, cool)

    def own_decode(self, ids: list[int], depth: int, steps: int) -> float:
        """``generate``'s time for ``steps`` new tokens (greedy, end-of-sequence ignored) after
        ``depth`` tokens in the cache, filled untimed, as ``decode`` fills it: the prompt is
        those tokens and the next, so every timed step is a one-token forward, the first
        reading ``ids[depth]``."""
        torch = self.torch
        n = depth + 1
        kw: dict[str, Any] = {
            "do_sample": False,
            "pad_token_id": self.tok.eos_token_id or 0,
            "max_new_tokens": steps,
            "min_new_tokens": steps,
        }
        with torch.inference_mode():
            for start in range(0, n - 1, FILL_CHUNK):
                out = self.model(
                    torch.tensor(
                        [ids[start : min(start + FILL_CHUNK, n - 1)]], device="mps"
                    ),
                    past_key_values=kw.get("past_key_values"),
                    use_cache=True,
                    logits_to_keep=1,
                )
                kw["past_key_values"] = self._cache_of(out)
            prompt = torch.tensor([ids[:n]], device="mps")
            self.sync()
            t0 = time.perf_counter()
            seq = self.model.generate(prompt, **kw)
            self.sync()
            elapsed = time.perf_counter() - t0
            kept = seq[0, n : n + pins.DECODE_TOKENS_KEPT]
            self.decoded.append(kept.tolist)
            return elapsed


class Helion(Transformers):
    """Transformers + Helion: the hub's ``helionize()`` with its defaults (Helion's linears,
    MLPs, norms, RoPE, attention and gated delta net; the in-place KV cache; float16 KV for
    float32 models; the last layer's work past attention for the kept positions only)."""

    def __init__(self, checkpoint: pins.Checkpoint) -> None:
        super().__init__(checkpoint)
        from transformers_helion_kernels_hub import (  # pyrefly: ignore[missing-import]
            helionize,
        )

        t0 = time.time()
        helionize(self.model)
        self.helionize_s = time.time() - t0
        self.linears = self.linear_report()
        self.counts = self.count_stand_in()
        self.tune_calls = count_tunes()

    def packed_class(self) -> type:
        """transformers' packed linear of this checkpoint's format."""
        if self.c.panel == "gguf":
            from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
                GgufLinear,
            )

            return GgufLinear
        from transformers.integrations.metal_quantization import (  # pyrefly: ignore[missing-import]
            MetalLinear,
        )

        return MetalLinear

    def linear_inputs(self) -> InputPeaks:
        """``InputPeaks`` of every packed linear.  In the prefill path's forward (512 tokens, the
        last 256 positions' logits) every packed linear gets 512 rows, or 256 (the LM head, and
        the last layer's MLP where the hub computes it for the kept positions alone), and the hub
        computes each through its module (its fused kernels, which bypass the modules, take at
        most 64 rows), so ``seen`` short of ``total`` there means a linear the hooks did not see:
        one that ran outside its module, or did not run."""
        Packed = self.packed_class()
        return InputPeaks(
            [(n, m) for n, m in self.model.named_modules() if isinstance(m, Packed)]
        )

    def linear_report(self) -> dict[str, Any]:
        """Which linears Helion's kernels compute: every packed linear's forward must be the
        hub's, and the packed linears must hold nearly all linear parameters (a model that
        loaded dense holds none)."""
        import torch.nn as nn

        Packed = self.packed_class()
        packed = dense = 0
        not_helion: list[str] = []
        dense_names: list[str] = []
        for name, m in self.model.named_modules():
            if isinstance(m, Packed):
                packed += m.in_features * m.out_features
                fwd = getattr(m.forward, "__func__", m.forward)
                if "helion" not in getattr(fwd, "__module__", ""):
                    not_helion.append(name)
            elif type(m) is nn.Linear:
                dense += m.in_features * m.out_features
                dense_names.append(name)
        share = packed / (packed + dense) if packed + dense else 0.0
        problem = None
        if not_helion:
            problem = f"{len(not_helion)} packed linears do not run Helion's kernels ({not_helion[:3]})"
        elif share < 0.95:
            problem = (
                f"only {share:.1%} of linear parameters are packed (loaded dense?)"
            )
        return {
            "packed_params": packed,
            "dense_params": dense,
            "packed_share": share,
            "dense_linears": dense_names[:20],
            "not_helion": not_helion[:20],
            "problem": problem,
        }

    def count_stand_in(self) -> dict[str, int]:
        """Counts the GGUF stand-in's calls that would mean a linear ran outside Helion's
        kernels (its matmul, or a dequantization at forward time); its row gathers (the
        packed embedding) are allowed."""
        counts = {"mul_mat_vec": 0, "dequantize": 0, "get_rows": 0}
        if self.c.panel != "gguf":
            return counts
        from transformers.integrations.gguf import (  # pyrefly: ignore[missing-import]
            kernels,
        )

        # The stand-in, or a published ggml-quantization build where one exists: either way,
        # its matmul or a dequantization at forward time would be a linear outside Helion's
        # kernels (a quantization type without a Helion kernel falls back to it).
        kernel = kernels._gguf_kernel
        if kernel is None or kernel is False:
            return counts
        for name in counts:
            original = getattr(kernel, name)

            def counted(
                *args: object, _name: str = name, _f: Callable[..., object] = original
            ) -> object:
                counts[_name] += 1
                return _f(*args)

            setattr(kernel, name, counted)
        return counts

    def teacher_forced(
        self, prefix: list[int], follow: list[int], fills: InputPeaks | None = None
    ) -> np.ndarray:
        """``prefix`` into a fresh cache (``FILL_CHUNK`` tokens at a time), then ``follow`` one
        token per step through the cache, as the timed decode runs: the log probabilities of
        each step [len(follow), vocabulary].  ``fills`` watches the fills of more than 16
        tokens."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            cache = None
            for start in range(0, len(prefix), FILL_CHUNK):
                step = torch.tensor([prefix[start : start + FILL_CHUNK]], device="mps")
                watch = (
                    fills.watch()
                    if fills is not None and step.shape[1] > 16
                    else contextlib.nullcontext()
                )
                with watch:
                    res = self.model(
                        step, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                cache = self._cache_of(res)
            for token in follow:
                res = self.model(
                    torch.tensor([[token]], device="mps"),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = self._cache_of(res)
                out.append(torch.log_softmax(res.logits[0, -1].float(), dim=-1).cpu())
        return torch.stack(out).numpy()

    def verify_logprobs(
        self,
        ids: list[int],
        depth: int,
        tokens: int,
        keep: int,
        fills: InputPeaks | None = None,
    ) -> np.ndarray:
        """``ids[:depth]`` into a fresh cache (``FILL_CHUNK`` tokens at a time, watched by
        ``fills``), then one forward over the next ``tokens`` tokens as the timed verify runs it,
        keeping the last ``keep`` positions' logits: log probabilities [keep, vocabulary]."""
        torch = self.torch
        with torch.inference_mode():
            cache = None
            for start in range(0, depth, FILL_CHUNK):
                step = torch.tensor(
                    [ids[start : min(start + FILL_CHUNK, depth)]], device="mps"
                )
                with fills.watch() if fills is not None else contextlib.nullcontext():
                    res = self.model(
                        step, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                cache = self._cache_of(res)
            res = self.model(
                torch.tensor([ids[depth : depth + tokens]], device="mps"),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=keep,
            )
            return torch.log_softmax(res.logits[0].float(), dim=-1).cpu().numpy()

    def stepped_logprobs(self, chunks: list[list[int]]) -> np.ndarray:
        """The decode path: every token of each chunk one per step through a fresh cache ->
        log probabilities (float32) at the scored positions [positions, vocabulary]."""
        torch = self.torch
        rows = scored_rows()
        out = []
        with torch.inference_mode():
            for chunk in chunks:
                cache = None
                for i, token in enumerate(chunk[: rows.stop]):
                    res = self.model(
                        torch.tensor([[token]], device="mps"),
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cache = self._cache_of(res)
                    if i >= rows.start:
                        lp = torch.log_softmax(res.logits[0, -1].float(), dim=-1)
                        out.append(lp.cpu())
        return torch.stack(out).numpy()


class Stock(Transformers):
    """Stock Transformers, the baseline: the checkpoint as ``Transformers`` loads it, nothing
    helionized, its packed linears computed by transformers' own integration with the pinned
    stock kernels (``pins.STOCK_KERNELS``, loaded from their snapshots through kernels'
    ``LOCAL_KERNELS``, which the driver sets): ggml-quantization for GGUF, MetalConfig's
    mlx-quantization-metal-kernels for mlx 4-bit; Transformers' default cache."""

    def __init__(self, checkpoint: pins.Checkpoint) -> None:
        super().__init__(checkpoint)
        from transformers import cache_utils  # pyrefly: ignore[missing-import]

        # The cache layer transformers' DynamicCache registers for full attention.
        self.cache_layer = cache_utils.DYNAMIC_LAYER_TYPE_MAPPING["full_attention"]
        self.own_gdn = False
        if checkpoint.panel == "gguf" and any(
            type(m).__name__ == "Qwen3_5GatedDeltaNet" for m in self.model.modules()
        ):
            # The pinned ggml-gated-delta-net's forward reads its cache from ``cache_params``,
            # which transformers 5.27 passes as ``cache``: grafted, a Qwen3.5 layer would run
            # without its convolution and recurrent state.  Stock keeps the model's own layer:
            # transformers' grafts again without that kernel (ggml-norm stays).
            from kernels import Mode  # pyrefly: ignore[missing-import]
            from kernels import kernelize  # pyrefly: ignore[missing-import]
            from kernels import use_kernel_mapping  # pyrefly: ignore[missing-import]
            from transformers.integrations.gguf.kernels import (  # pyrefly: ignore[missing-import]
                get_ggml_layer_mapping,
            )

            mapping = {
                k: v
                for k, v in get_ggml_layer_mapping().items()
                if k != "Qwen3_5GatedDeltaNet"
            }
            with use_kernel_mapping(mapping, inherit_mapping=False):
                kernelize(self.model, mode=Mode.INFERENCE, device="mps")
            self.own_gdn = True

    def kernel_report(self) -> dict[str, Any]:
        """What stock Transformers ran (``loaded_kernels``) and why it is not the pinned stock:
        the GGUF stand-in stood in for ggml-quantization, the format's linear kernel did not
        load, a Hub kernel module loaded from outside its pinned snapshot, a GGUF model's
        attention is not the ggml-attn kernel transformers sets, or the cache layer
        transformers registers is not its default.  Call it after a measurement ran (the MLX
        kernel loads at the first call)."""
        from transformers import cache_utils  # pyrefly: ignore[missing-import]

        files = loaded_kernels()
        attn = self.model.config._attn_implementation
        linear = (
            "ggml-quantization"
            if self.c.panel == "gguf"
            else "mlx-quantization-metal-kernels"
        )
        outside = []
        for name, paths in files.items():
            want = pins.stock_kernel_dir(name) if name in pins.STOCK_KERNELS else None
            if want is None or any(not f.startswith(f"{want}/") for f in paths):
                outside.append(name)
        problem = None
        if self.stand_in:
            problem = "the GGUF stand-in stands in for the stock kernel"
        elif linear not in files:
            problem = f"{pins.STOCK_KERNELS[linear]['repo']} did not load"
        elif outside:
            problem = (
                f"Hub kernels loaded from outside their pinned snapshots: {outside}"
            )
        elif self.c.panel == "gguf" and attn != pins.STOCK_KERNELS["ggml-attn"]["repo"]:
            problem = f"the attention is {attn}, not {pins.STOCK_KERNELS['ggml-attn']['repo']}"
        elif self.cache_layer is not cache_utils.DynamicLayer:
            problem = (
                f"the cache layer is {self.cache_layer.__name__}, not DynamicLayer"
            )
        return {
            "loaded_kernels": files,
            "attn_implementation": attn,
            "cache_layer": self.cache_layer.__name__,
            # Qwen3.5's gated delta net: the model's own layer (the pinned kernel would lose
            # its state), None for a model without one.
            "gated_delta_net": "the model's own" if self.own_gdn else None,
            "problem": problem,
        }


def loaded_kernels() -> dict[str, list[str]]:
    """The Hugging Face Kernels Hub kernels this process loaded: each repository's name (its
    stock kernel's name in ``pins.STOCK_KERNELS`` when it is one) -> the files of its modules in
    ``sys.modules``."""
    by_dir = {
        "kernels--" + k["repo"].replace("/", "--"): name
        for name, k in pins.STOCK_KERNELS.items()
    }
    out: dict[str, set[str]] = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None) or ""
        hit = re.search(r"(kernels--[^/]+--[^/]+)/", f)
        if hit:
            out.setdefault(by_dir.get(hit[1], hit[1]), set()).add(f)
    return {name: sorted(fs) for name, fs in sorted(out.items())}


def dense_rows(self: GgufEmbedding, input_ids: torch.Tensor) -> torch.Tensor:
    """A packed GGUF embedding's rows for ``input_ids`` in float32, by transformers' own
    unpacking of the gathered blocks (the dense reference's ``GgufEmbedding.forward``: the
    hub's stand-in would look them up with Helion's row kernels)."""
    import torch
    from transformers.integrations.gguf import (  # pyrefly: ignore[missing-import]
        dequant,
    )

    flat = input_ids.reshape(-1)
    rows = dequant.dequantize(
        self.weight.index_select(0, flat), self.ggml_type, torch.float32
    )
    return rows.reshape(*input_ids.shape, self.embedding_dim)


class Dense(Transformers):
    """The dense fp32 reference: the packed model with every quantized linear and embedding
    unpacked to float32 when it runs (transformers' own GGUF unpacking; mlx's affine formula)
    and computed in float32, the rest of the model in float32: the dense model's function,
    without holding it (Qwen3.5 27B would not fit a 64 GB Mac in float32)."""

    def __init__(self, checkpoint: pins.Checkpoint) -> None:
        import torch
        import torch.nn.functional as F

        # Transformers' own attention, not the ggml-attn kernel it sets for a packed GGUF model.
        super().__init__(checkpoint, dtype=torch.float32, attn_implementation="sdpa")
        if checkpoint.panel == "gguf":
            # And the model's PyTorch layers in place of the ggml Hub kernels transformers
            # grafts onto a packed GGUF model's norms and gated delta nets: kernelize with no
            # mapping resets every kernelized layer to its own forward.
            from kernels import Mode  # pyrefly: ignore[missing-import]
            from kernels import kernelize  # pyrefly: ignore[missing-import]
            from kernels import use_kernel_mapping  # pyrefly: ignore[missing-import]

            with use_kernel_mapping({}, inherit_mapping=False):
                kernelize(self.model, mode=Mode.INFERENCE, device="mps")
        # load_mlx keeps what is not a packed weight (norms, a convolution's weight) in its
        # stored dtype; every floating parameter and buffer in float32 (packed weights are
        # integers and stay as they are; transformers refuses .float() on a quantized model).
        for t in [*self.model.parameters(), *self.model.buffers()]:
            if t.is_floating_point() and t.dtype != torch.float32:
                t.data = t.data.float()
        if checkpoint.panel == "gguf":
            from transformers.integrations.gguf import (  # pyrefly: ignore[missing-import]
                dequant,
            )
            from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
                GgufEmbedding,
            )
            from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
                GgufLinear,
            )

            GgufEmbedding.forward = dense_rows

            def forward(self: GgufLinear, x: torch.Tensor) -> torch.Tensor:
                w = dequant.dequantize(self.weight, self.ggml_type, torch.float32)
                flat = x.reshape(-1, self.in_features).float()
                perm = self.input_permutation
                if perm is not None:
                    assert isinstance(perm, torch.Tensor)
                    flat = flat.index_select(1, perm)
                bias = None if self.bias is None else self.bias.float()
                out = F.linear(
                    flat, w.reshape(self.out_features, self.in_features), bias
                )
                return out.reshape(*x.shape[:-1], self.out_features)

            GgufLinear.forward = forward
        else:
            from transformers.integrations.metal_quantization import (  # pyrefly: ignore[missing-import]
                MetalLinear,
            )

            def forward(self: MetalLinear, x: torch.Tensor) -> torch.Tensor:
                w = unpack_affine(
                    self.weight, self.scales, self.qbiases, self.group_size, self.bits
                )
                bias = None if self.bias is None else self.bias.float()
                return F.linear(x.float(), w, bias)

            MetalLinear.forward = forward  # pyrefly: ignore[bad-assignment]
        floats = [*self.model.parameters(), *self.model.buffers()]
        assert all(t.dtype == torch.float32 for t in floats if t.is_floating_point()), (
            "the dense reference holds a floating tensor that is not float32"
        )


# ------------------------------------------------------------------------------- mlx-lm
class MlxLm:
    """mlx-lm at the campaign's pin on the same mlx 4-bit checkpoint."""

    def __init__(self, checkpoint: pins.Checkpoint) -> None:
        import mlx.core as mx
        from mlx_lm import load  # pyrefly: ignore[missing-import]
        from mlx_lm.models.cache import (  # pyrefly: ignore[missing-import]
            make_prompt_cache,
        )

        self.mx, self.make_cache = mx, make_prompt_cache
        # Per decode, a function reading back its first greedy tokens (``decoded``).
        self.decoded: list[Callable[[], list[int]]] = []
        # The long-forward rule of the measurement running (``measure``; None outside one).
        self.pacing: Pacing | None = None
        root = pins.checkpoint_dir(checkpoint)
        assert root is not None, f"{checkpoint.repo} is not downloaded"
        t0 = time.time()
        loaded = load(str(root))
        self.model, self.tok = loaded[0], loaded[1]
        self.load_s = time.time() - t0

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def _fill(self, ids: list[int], cache: list[Any]) -> None:
        """mlx-lm's generate_step prompt loop: chunks of 2048 tokens that only fill the cache."""
        mx = self.mx
        done = 0
        while done < len(ids):
            n = min(FILL_CHUNK, len(ids) - done)
            t0 = time.perf_counter()
            self.model(mx.array(ids[done : done + n])[None], cache=cache)
            mx.eval([c.state for c in cache])
            forward_took(self.pacing, time.perf_counter() - t0)
            done += n
            mx.clear_cache()

    def prefill(self, ids: list[int]) -> float:
        mx = self.mx
        cache = self.make_cache(self.model)
        before_timed(self.pacing)
        t0 = time.perf_counter()
        self._fill(ids[:-1], cache)
        t1 = time.perf_counter()
        logits = self.model(mx.array(ids[-1:])[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        end = time.perf_counter()
        forward_took(self.pacing, end - t1)
        return end - t0

    def prefill_at(self, ids: list[int], depth: int) -> float:
        """The timed prefill of ``ids[depth:]`` (as ``prefill`` times it) into a fresh cache
        that ``ids[:depth]`` filled first, untimed, right before it (a prefill-only run's
        untimed full work: ``measure_prefill_cooled``)."""
        return self.prompt_on(self.fill_context(ids[:depth]), ids[depth:])

    def fill_context(self, ids: list[int]) -> object:
        """A fresh cache that ``ids`` filled, untimed, its state evaluated."""
        cache = self.make_cache(self.model)
        if ids:
            self._fill(ids, cache)
        return cache

    def prompt_on(self, cache: object, ids: list[int]) -> float:
        """The timed prefill of ``ids`` on ``cache`` (``fill_context``'s), as ``prefill``
        times it."""
        mx = self.mx
        cache = cast("list[Any]", cache)
        t0 = time.perf_counter()
        self._fill(ids[:-1], cache)
        logits = self.model(mx.array(ids[-1:])[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        return time.perf_counter() - t0

    def burst_ready(self) -> None:
        """The clock-up burst's matrix (the probe's sizes, ``BURST_N``), made and evaluated,
        and one batch of its matmuls (first calls), untimed: before the cooldown, so that
        ``burst`` is matmul time alone."""
        mx = self.mx
        self.burst_matrix = mx.random.normal((BURST_N, BURST_N)).astype(mx.float16)
        mx.eval([self.burst_matrix @ self.burst_matrix for _ in range(4)])

    def burst(self, seconds: float) -> list[float]:
        """A prefill-only run's clock-up: dense float16 matmuls of ``burst_ready``'s matrix
        until ``seconds`` have passed, evaluated at the end; its span (wall clock)."""
        mx = self.mx
        a = self.burst_matrix
        start, t0 = time.time(), time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            mx.eval([a @ a for _ in range(4)])
        return [start, start + time.perf_counter() - t0]

    @staticmethod
    def arrays_state(c: object) -> tuple[list[Any], object, object]:
        """A saved copy of an ArraysCache's state (Qwen3.5's gated delta net), whose arrays the
        layers replace rather than write into.  Any other cache that cannot be trimmed (a
        RotatingKVCache past its window) writes into its arrays: no rollback, so refused."""
        from mlx_lm.models.cache import ArraysCache  # pyrefly: ignore[missing-import]

        if not isinstance(c, ArraysCache):
            raise TypeError(f"verify cannot roll back a {type(c).__name__}")
        return list(c.cache), c.left_padding, c.lengths

    def verify(self, ids: list[int], depth: int, tokens: int) -> float:
        """One forward over ``tokens`` new tokens against a cache of ``depth`` tokens, filled
        untimed as ``decode`` fills it, evaluated for the last position's logits (mlx-lm's
        model computes its head over all ``tokens`` rows: memory-bound at these sizes, about
        the cost of one), after the same forward once untimed."""
        mx = self.mx
        cache = self.make_cache(self.model)
        self._fill(ids[:depth], cache)
        x = mx.array(ids[depth : depth + tokens])[None]
        # The same forward once untimed, then the cache rolled back to ``depth``: a KV cache
        # trimmed, as mlx-lm's speculative decoding trims it, other layers' state restored.
        # No buffer-cache flush between them, so the timed forward starts warm.
        saved = [None if c.is_trimmable() else self.arrays_state(c) for c in cache]
        # After a long fill the cooldown comes before the untimed forward, so the timed one
        # still follows it warm; a second only if the untimed forward was long itself.
        before_timed(self.pacing)
        t0 = time.perf_counter()
        mx.eval(self.model(x, cache=cache)[:, -1, :])
        forward_took(self.pacing, time.perf_counter() - t0)
        for c, state in zip(cache, saved, strict=True):
            if state is None:
                c.trim(tokens)
            else:
                c.state = state
        mx.eval(x)
        before_timed(self.pacing)
        t0 = time.perf_counter()
        logits = self.model(x, cache=cache)[:, -1, :]
        mx.eval(logits)
        elapsed = time.perf_counter() - t0
        forward_took(self.pacing, elapsed)
        return elapsed

    def verify_cooled(
        self,
        ids: list[int],
        depth: int,
        sizes: list[int],
        reps: int,
        cool: Callable[[], dict[str, Any] | None] | None,
    ) -> dict[str, Any]:
        """The verify sizes timed cooled (``verify_block``): the cache filled once with
        ``depth`` tokens, each size's forward once untimed, then ``cool``, then one untimed
        forward of the first size, then every size's ``reps`` timed forwards back to back, the
        cache rolled back to ``depth`` after each forward, untimed (a KV cache trimmed, other
        layers' state restored, as ``verify``)."""
        mx = self.mx
        cache = self.make_cache(self.model)
        self._fill(ids[:depth], cache)
        xs = {n: mx.array(ids[depth : depth + n])[None] for n in sizes}
        mx.eval(list(xs.values()))
        saved = [None if c.is_trimmable() else self.arrays_state(c) for c in cache]
        model = self.model

        def run(n: int, _: object) -> None:
            mx.eval(model(xs[n], cache=cache)[:, -1, :])

        def rollback(n: int) -> None:
            # A KV cache trimmed; an ArraysCache given a fresh list of its saved arrays (its
            # layers replace the list's items, so a list put back once would be advanced by
            # the next forward and never restore depth again).
            for c, state in zip(cache, saved, strict=True):
                if state is None:
                    c.trim(n)
                else:
                    c.state = (list(state[0]), state[1], state[2])

        return verify_block(None, run, rollback, sizes, reps, cool)

    def decode(self, ids: list[int], depth: int, steps: int) -> float:
        mx = self.mx
        cache = self.make_cache(self.model)
        if depth:
            self._fill(ids[:depth], cache)
        nxt = mx.array(ids[depth : depth + 1])
        mx.eval(nxt)
        picked = []
        t0 = time.perf_counter()
        for _ in range(steps):
            logits = self.model(nxt[None], cache=cache)[:, -1, :]
            nxt = mx.argmax(logits, axis=-1)
            mx.eval(nxt)
            picked.append(nxt)
        elapsed = time.perf_counter() - t0
        kept = picked[: pins.DECODE_TOKENS_KEPT]
        self.decoded.append(lambda: [int(cast("int", t.item())) for t in kept])
        return elapsed

    def own_decode(self, ids: list[int], depth: int, steps: int) -> float:
        """``stream_generate``'s time for ``steps`` tokens (greedy, its default sampler;
        end-of-sequence tokens ignored, as ``mlx_lm.benchmark`` does) after ``depth`` tokens
        in the prompt cache, filled untimed, as ``decode`` fills it: the prompt is the next
        token, so every timed step is a one-token forward, the first reading ``ids[depth]``."""
        from mlx_lm import stream_generate  # pyrefly: ignore[missing-import]

        cache = self.make_cache(self.model)
        self._fill(ids[:depth], cache)
        self.tok._eos_token_ids = set()
        count = 0
        picked = []
        t0 = time.perf_counter()
        for response in stream_generate(
            self.model,
            self.tok,
            ids[depth : depth + 1],
            max_tokens=steps,
            prompt_cache=cache,
        ):
            count += 1
            if count <= pins.DECODE_TOKENS_KEPT:
                picked.append(response.token)
        elapsed = time.perf_counter() - t0
        assert count == steps, f"stream_generate yielded {count} tokens"
        self.decoded.append(lambda: [int(t) for t in picked])
        return elapsed

    def logprobs(self, chunks: list[list[int]]) -> np.ndarray:
        """The prefill path: the model called once on each chunk, through a fresh cache ->
        log probabilities (float32) at the scored positions [positions, vocabulary]."""
        mx = self.mx
        rows = scored_rows()
        out = []
        for chunk in chunks:
            logits = self.model(
                mx.array(chunk)[None], cache=self.make_cache(self.model)
            )
            lg = logits[0, rows.start : rows.stop].astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            mx.eval(lp)
            out.append(np.array(lp))
        return np.concatenate(out)

    def float32_logprobs(
        self, chunks: list[list[int]]
    ) -> tuple[np.ndarray, dict[str, int]]:
        """``stepped_logprobs`` with the model cast to float32, so that mlx-lm computes its
        definition of the model at float32 precision, as the dense reference does: ``set_dtype``
        casts every floating parameter (the quantized layers' scales and biases, so the weights
        they dequantize to are the dense reference's exactly, norms, unquantized embeddings) and
        leaves the packed weights as they are.  One token per call, as llama.cpp's decode path:
        an M5's float32 products over a window run at reduced precision (Llama 3.1 4-bit:
        3.8e-6 from the dense reference over windows, 8e-11 stepped).  Returns the log
        probabilities and the count of parameter arrays per dtype after the cast, refusing one
        still in another floating dtype, or a quantized model with no scales cast.  Leaves the
        model in float32."""
        from mlx.utils import tree_flatten  # pyrefly: ignore[missing-import]

        mx = self.mx
        self.model.set_dtype(mx.float32)
        params = cast("list[tuple[str, Any]]", tree_flatten(self.model.parameters()))
        left = [
            k
            for k, v in params
            if mx.issubdtype(v.dtype, mx.floating) and v.dtype != mx.float32
        ]
        assert not left, f"parameters not cast to float32: {left[:5]}"
        assert any(
            k.endswith(".scales") and v.dtype == mx.float32 for k, v in params
        ), "no quantized layer's scales were cast to float32"
        counts = Counter(str(v.dtype).removeprefix("mlx.core.") for _, v in params)
        return self.stepped_logprobs(chunks), dict(counts)

    def stepped_logprobs(self, chunks: list[list[int]]) -> np.ndarray:
        """The decode path: every token of each chunk one per call through a fresh cache,
        each evaluated before the next -> log probabilities (float32) at the scored positions
        [positions, vocabulary]."""
        mx = self.mx
        rows = scored_rows()
        out = []
        for chunk in chunks:
            cache = self.make_cache(self.model)
            for i, token in enumerate(chunk[: rows.stop]):
                logits = self.model(mx.array([[token]]), cache=cache)
                if i < rows.start:
                    mx.eval([c.state for c in cache])
                    continue
                lg = logits[0, -1].astype(mx.float32)
                lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                mx.eval(lp)
                out.append(np.array(lp))
        return np.stack(out)


# ---------------------------------------------------------------------------- llama.cpp
class Cooldown:
    """The GPU cooldown before each measurement: wait until the GPU has been idle for
    ``need_s`` seconds in a row, up to ``cap_s`` (``monitor.wait_gpu_idle``, from IOReport);
    nothing when ``need_s`` is 0.  Calling it returns what the wait recorded (None without a
    wait)."""

    def __init__(self, need_s: float, cap_s: float) -> None:
        self.need_s, self.cap_s = need_s, cap_s
        self.gpu: monitor.GpuState | None = None
        if need_s > 0:
            with contextlib.suppress(OSError, RuntimeError):
                self.gpu = monitor.GpuState()

    def __call__(self) -> dict[str, Any] | None:
        if self.need_s <= 0:
            return None
        return monitor.wait_gpu_idle(self.gpu, self.need_s, self.cap_s)


class CooldownGaveUp(Exception):
    """A cooldown inside a measurement (``Pacing``) that gave up: the measurements end, and the
    unit is spoiled (``record``: what the wait recorded)."""

    def __init__(self, record: dict[str, Any]) -> None:
        super().__init__(f"the cooldown gave up: {record}")
        self.record = record


class Pacing:
    """The long-forward rule (``pins.LONG_FORWARD_S``) over one block of prefill or verify
    measurements (one cooldown precedes the block: ``blocks``): every forward reports its time
    (``forward``), and at a timed repetition's pace points (``before_timed``: before a verify's
    untimed forward, after its cache fill, and before the timed forward) the cooldown (``cool``)
    runs again when a forward longer than the rule's seconds ran since the last cooldown, so that
    no timed forward starts on a GPU a long forward of its own engine just heated.  The untimed
    repetitions report their forwards but wait at none (``timed`` False).  A measurement's
    ``record`` (from its ``begin``) holds its longest forward, each cooldown and the timed
    repetitions (from 0) one preceded (``paced``); a long forward still waiting for its cooldown
    carries over to the block's next measurement."""

    def __init__(self, cool: Callable[[], dict[str, Any] | None] | None) -> None:
        self.cool = cool
        self.timed = False
        self.rep = 0
        self.pending = False
        self.begin()

    def begin(self) -> None:
        """Start a measurement's record."""
        self.longest = 0.0
        self.cooldowns: list[dict[str, Any]] = []
        self.paced: list[int] = []

    def forward(self, seconds: float) -> None:
        self.longest = max(self.longest, seconds)
        self.pending = self.pending or seconds > pins.LONG_FORWARD_S

    def before_timed(self) -> None:
        if not (self.timed and self.pending):
            return
        self.pending = False
        cooled = self.cool() if self.cool is not None else None
        if cooled is None:
            return
        self.cooldowns.append(cooled)
        self.paced.append(self.rep)
        if not cooled["cooled"]:
            raise CooldownGaveUp(cooled)

    def record(self) -> dict[str, Any]:
        return {
            "threshold_s": pins.LONG_FORWARD_S,
            "longest_s": self.longest,
            "cooldowns": self.cooldowns,
            "paced": self.paced,
        }


def before_timed(pacing: Pacing | None) -> None:
    """``Pacing.before_timed`` inside a measurement; nothing outside one."""
    if pacing is not None:
        pacing.before_timed()


def forward_took(pacing: Pacing | None, seconds: float) -> None:
    """``Pacing.forward`` inside a measurement; nothing outside one."""
    if pacing is not None:
        pacing.forward(seconds)


def llama_bench(
    checkpoint: pins.Checkpoint,
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
    verify_only: bool = False,
    prefill_delay_s: int | None = None,
    prefill_depth: int = 0,
) -> dict[str, Any]:
    """llama-bench's tests on the GGUF file, ``reps`` repetitions each after its warm-up run: one
    invocation per block of ``blocks()`` (decode; the verify sizes together; prefill), in
    ``pins.MEASUREMENTS``' order, each after the cooldown (``cool``; its record in each of the
    block's measurements' ``cooldown``).  Decode runs ``pins.DECODE_WARM`` more repetitions first, in
    the same invocation, and keeps its last ``reps`` (``-r`` of their sum).  A cooldown that gave
    up ends the measurements: the unit is spoiled anyway (its record holds that cooldown alone).
    Its decode is its own loop, so it stands for both modes.  Each test's ``spans`` are its kept
    repetitions' wall-clock spans (``run_jsonl``).  ``verify_only``: the verify block alone (a
    verify-only run; llama-bench restores the filled state for each repetition, so its timed
    forwards follow no fill of their own but the first's).  ``prefill_delay_s`` (a
    prefill-only run, its context of ``prefill_depth`` tokens): the prefill alone, as
    ``llama_bench_prefill_cooled`` runs it."""
    if prefill_delay_s is not None:
        return llama_bench_prefill_cooled(
            checkpoint, reps, prefill_delay_s, prefill_depth
        )
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None, f"{checkpoint.repo} is not downloaded"
    model = str(root / checkpoint.gguf_file)
    binary = str(pins.llama_cpp_dir() / "llama-bench")
    common = [binary, "-m", model, *pins.LLAMA_CPP["bench_args"]]
    runs = []
    chosen = [b for b in blocks() if not verify_only or b[0]["phase"] == "verify"]
    for block in chosen:
        m = block[0]
        decode = m["phase"] == "decode"
        sizes = ",".join(str(b["tokens"]) for b in block)
        tests = ["-p", "0", "-n", sizes] if decode else ["-p", sizes, "-n", "0"]
        r = reps + pins.DECODE_WARM if decode else reps
        runs.append(
            [
                *common,
                "-r",
                str(r),
                "-o",
                "jsonl",
                "--progress",
                *tests,
                "-d",
                str(m["depth"]),
            ]
        )
    out: dict[str, Any] = {"commands": runs, "measurements": {}}
    for block, cmd in zip(chosen, runs, strict=True):
        cooled = cool() if cool is not None else None
        if cooled is not None and not cooled["cooled"]:
            out["measurements"][key(block[0], pins.MODES[0])] = {"cooldown": cooled}
            break
        for row, spans in run_jsonl(cmd):
            label = test_label(row)
            seconds = [ns * 1e-9 for ns in row["samples_ns"]]
            if block[0]["phase"] == "decode":
                seconds, spans = seconds[-reps:], spans[-reps:]
            summary = {
                **summarize_reps(seconds, row["n_prompt"] or row["n_gen"]),
                "spans": spans,
                "cooldown": cooled,
            }
            if block[0]["phase"] != "decode":
                # llama-bench runs its repetitions back to back: no cooldown can follow a long
                # forward, so a timed one over the rule's seconds leaves its timed forwards
                # uncooled (its untimed warm-up and cache fill are not observable).
                summary["long_forward"] = {
                    "threshold_s": pins.LONG_FORWARD_S,
                    "longest_s": max(seconds),
                    "cooldowns": [],
                    "paced": [],
                    "uncooled": max(seconds) > pins.LONG_FORWARD_S,
                }
            if label.startswith("tg"):
                for mode in pins.MODES:
                    out["measurements"][f"{label}|{mode}"] = summary
            else:
                out["measurements"][label] = summary
            out.setdefault(
                "build",
                {
                    k: row.get(k)
                    for k in ("build_commit", "build_number", "backends", "gpu_info")
                },
            )
    return out


def llama_bench_prefill_cooled(
    checkpoint: pins.Checkpoint, reps: int, delay_s: int, depth: int
) -> dict[str, Any]:
    """A prefill-only run's llama.cpp prefill, timed on a cooled GPU with its clock up: one
    llama-bench invocation of the prompt test at depths 0 and ``depth``, one repetition each,
    no warm-up run of its own and its sleep of ``delay_s`` seconds before each test
    (``--delay``, after the test's context is made and cleared).  The depth-0 test is the
    warm-up (pipelines compiled on the device, first calls), kept as ``warmup_s`` and not
    timed.  The second runs in a fresh context of the same loaded model after its sleep: its
    untimed fill of ``depth`` tokens (not cached: no earlier test ran at that depth) brings
    the GPU's clock up right before its timed prompt at that depth: a 2048-token prompt after
    a context of the same depth as the other engines' (llama-bench's tokens are random).  Its
    clock-up is that one fill, not ``measure_prefill_cooled``'s matmul burst, which nothing
    can run inside llama-bench between its fill and its prompt; a second test at the same
    depth would restore the saved state and skip its fill, so one timed repetition
    (``reps`` 1).  The post-check judges the prompt's first second, its clock-up's end, as it
    judges the end of the other engines' burst.  No cooldown of the driver's precedes the
    invocation: the first test's sleep is the warm-up's."""
    assert reps == 1, "a prefill-only llama.cpp unit times one repetition"
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None, f"{checkpoint.repo} is not downloaded"
    (block,) = [b for b in blocks() if b[0]["phase"] == "prefill"]
    (m,) = block
    cmd = [
        str(pins.llama_cpp_dir() / "llama-bench"),
        "-m",
        str(root / checkpoint.gguf_file),
        *pins.LLAMA_CPP["bench_args"],
        "-r",
        "1",
        "--no-warmup",
        "--delay",
        str(delay_s),
        "-o",
        "jsonl",
        "--progress",
        "-p",
        str(m["tokens"]),
        "-n",
        "0",
        "-d",
        f"0,{depth}",
    ]
    rows = run_jsonl(cmd)
    assert [row["n_depth"] for row, _ in rows] == [0, depth], (
        f"llama-bench ran depths {[row['n_depth'] for row, _ in rows]}, not [0, {depth}]"
    )
    (warm, _), (timed, spans) = rows
    return {
        "commands": [cmd],
        "build": {
            k: timed.get(k)
            for k in ("build_commit", "build_number", "backends", "gpu_info")
        },
        "measurements": {
            key(m): {
                **summarize_reps([timed["samples_ns"][0] * 1e-9], m["tokens"]),
                "spans": spans[:1],
                "cooldown": None,
                "prefill_cooled": True,
                "depth": depth,
                "delay_s": delay_s,
                "warmup_s": warm["samples_ns"][0] * 1e-9,
            }
        },
    }


# llama-bench's --progress line written right after a timed repetition's clock starts (the
# test's index, from 1, in its invocation).
TIMED_REP = re.compile(r"benchmark (\d+)/\d+: (?:prompt|generation) run \d+/\d+$")


def run_jsonl(cmd: list[str]) -> list[tuple[dict[str, Any], list[list[float]]]]:
    """llama-bench's JSON lines (``-o jsonl``, one per test, in order), each with its timed
    repetitions' wall-clock spans.  With ``--progress`` llama-bench writes "benchmark i/N:
    prompt|generation run k/R" to stderr right after a timed repetition's clock starts; the
    k-th such line of test i starts that row's k-th repetition, which lasts its
    ``samples_ns[k]`` (no spans when the counts differ).  Raises ``CalledProcessError`` (with
    its stderr) when ``cmd`` fails."""
    starts: dict[int, list[float]] = {}
    out: list[str] = []
    err: list[str] = []

    def read_err(stream: IO[str]) -> None:
        for line in stream:
            now = time.time()
            if m := TIMED_REP.search(line.rstrip("\n")):
                starts.setdefault(int(m.group(1)), []).append(now)
            err.append(line)

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert proc.stdout is not None and proc.stderr is not None
    reader = threading.Thread(target=read_err, args=(proc.stderr,))
    reader.start()
    out.extend(proc.stdout)
    reader.join()
    rc = proc.wait()
    if rc:
        raise subprocess.CalledProcessError(rc, cmd, stderr="".join(err))
    rows = []
    for i, line in enumerate(line for line in out if line.strip()):
        row = json.loads(line)
        ts, ns = starts.get(i + 1, []), row["samples_ns"]
        spans = (
            [[t, t + n * 1e-9] for t, n in zip(ts, ns, strict=True)]
            if len(ts) == len(ns)
            else []
        )
        rows.append((row, spans))
    return rows


def test_label(row: dict[str, Any]) -> str:
    """llama-bench's JSON row -> the label of the measurement it is ("tg128", "verify4",
    "pp2048"): its tg test, a pp test at the verify depth, or a pp test from an empty cache."""
    n_prompt, n_gen, depth = row["n_prompt"], row["n_gen"], row.get("n_depth") or 0
    for m in pins.MEASUREMENTS:
        if (m["phase"] == "decode") != bool(n_gen) or m["depth"] != depth:
            continue
        if m["tokens"] == (n_gen or n_prompt) and not (n_gen and n_prompt):
            return m["label"]
    raise ValueError(f"not one of the measurements: {row}")


def gguf_bos(path: Path, tokens: list[int]) -> int | None:
    """The BOS id llama.cpp puts first in each chunk (``tokenizer.ggml.add_bos_token`` and
    ``bos_token_id`` of the GGUF file; without the flag, whether its tokens of the text start
    with BOS), or None when it adds none."""
    from gguf import GGUFReader  # pyrefly: ignore[missing-import]

    fields = GGUFReader(str(path)).fields

    def value(name: str) -> int | None:
        f = fields.get(name)
        return None if f is None else f.parts[f.data[0]].tolist()[0]

    bos = value("tokenizer.ggml.bos_token_id")
    add = value("tokenizer.ggml.add_bos_token")
    if add is None:
        add = bos is not None and tokens[:1] == [bos]
    return bos if add else None


def llama_perplexity(
    checkpoint: pins.Checkpoint, text: Path, base: Path, chunks: int, batch: list[str]
) -> list[str]:
    """llama-perplexity's log probabilities over the check's first ``chunks`` windows into
    ``base`` (``--kl-divergence-base``), with the batch flags ``batch``; returns the command."""
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None
    cmd = [
        str(pins.llama_cpp_dir() / "llama-perplexity"),
        "-m",
        str(root / checkpoint.gguf_file),
        *pins.LLAMA_CPP["bench_args"],
        *batch,
        "-f",
        str(text),
        "-c",
        str(pins.TEXT["n_ctx"]),
        "--chunks",
        str(chunks),
        "--kl-divergence-base",
        str(base),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return cmd


def stepped_check(
    decode: np.ndarray, stepped: np.ndarray, n_vocab: int
) -> dict[str, Any]:
    """llama.cpp's decode-path rows against a stepped run's over the same window (both
    ``read_kld_base`` rows [positions, nv]): the largest difference of their stored values as
    log probabilities and their top-1 agreement (both None when a value is not finite)."""
    a, b = kld_values(decode, n_vocab), kld_values(stepped, n_vocab)
    diff = np.abs(a - b)
    finite = bool(np.isfinite(diff).all())
    return {
        "positions": len(a),
        # None when a stored scale or minimum is not finite (nothing to state).
        "max_abs_diff": float(diff.max()) if finite else None,
        "top1": float((a.argmax(-1) == b.argmax(-1)).mean()) if finite else None,
    }


def llama_reference(
    checkpoint: pins.Checkpoint, text: Path, out: Path
) -> dict[str, Any]:
    """llama-perplexity's log probabilities over the check's windows on both paths (files kept
    beside ``out``), its tokens the files' own: ``prefill`` with a batch and micro-batch of one
    window (``-b``/``-ub`` n_ctx), ``decode`` with one-token micro-batches (``-ub 1``), the latter
    checked against a run of one-token batches (``-b 1``) over the first window."""
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None
    n_ctx = str(pins.TEXT["n_ctx"])
    batches = {
        "prefill": ["-b", n_ctx, "-ub", n_ctx],
        "decode": ["-b", n_ctx, "-ub", "1"],
    }
    paths: dict[str, Any] = {}
    tokens: list[int] | None = None
    for path, batch in batches.items():
        base = out.with_suffix(f".{path}.kld")
        cmd = llama_perplexity(checkpoint, text, base, pins.TEXT["chunks"], batch)
        got, _, _ = read_kld_base(base)
        assert tokens in (None, got), "llama-perplexity's runs read different tokens"
        tokens = got
        paths[path] = {"command": cmd, "logprobs": str(base), "format": "kld"}
    assert tokens is not None
    stepped_base = out.with_suffix(".stepped.kld")
    cmd = llama_perplexity(checkpoint, text, stepped_base, 1, ["-b", "1", "-ub", "1"])
    _, decode_rows, n_vocab = read_kld_base(Path(paths["decode"]["logprobs"]))
    _, stepped_rows, _ = read_kld_base(stepped_base)
    stepped = {
        "command": cmd,
        **stepped_check(decode_rows[0], stepped_rows[0], n_vocab),
    }
    stepped_base.unlink()
    bos = gguf_bos(root / checkpoint.gguf_file, tokens)
    return {
        "tokens": tokens,
        "bos": bos,
        "chunks_sha256": chunks_digest(chunk_inputs(tokens, bos)),
        "paths": paths,
        "stepped": stepped,
    }


def read_kld_base(path: Path) -> tuple[list[int], np.ndarray, int]:
    """A ``--kl-divergence-base`` file -> its tokens, its rows, [chunk, position, nv] uint16,
    and its vocabulary size; the rows hold,
    per chunk and scored position (n_ctx // 2 .. n_ctx - 2), two floats (scale, minimum log
    probability) and n_vocab rounded logits (perplexity.cpp's log_softmax).  The file:
    ``_logits_``, n_ctx, n_vocab, n_chunk (int32), the tokens, then the rows."""

    raw = path.read_bytes()
    assert raw[:8] == b"_logits_", f"{path}: not a llama-perplexity logits file"
    n_ctx, n_vocab, n_chunk = (
        int(x) for x in np.frombuffer(raw, dtype=np.int32, count=3, offset=8)
    )
    offset = 8 + 12
    tokens = np.frombuffer(raw, dtype=np.int32, count=n_chunk * n_ctx, offset=offset)
    offset += 4 * n_chunk * n_ctx
    nv = 2 * ((n_vocab + 1) // 2) + 4
    n_rows = n_ctx - 1 - n_ctx // 2
    rows = np.frombuffer(
        raw, dtype=np.uint16, count=n_chunk * n_rows * nv, offset=offset
    )
    return tokens.tolist(), rows.reshape(n_chunk, n_rows, nv), n_vocab


def kld_values(rows: np.ndarray, n_vocab: int) -> np.ndarray:
    """``read_kld_base``'s rows of one or more positions -> their stored values as log
    probabilities, as perplexity.cpp reads them back: scale * value + minimum, where the minimum
    is the bottom of the 16-nat window below the largest logit (every token at or below it is
    stored as 0)."""

    head = np.ascontiguousarray(rows[..., :4]).view(np.float32)
    scale, floor = head[..., 0:1], head[..., 1:2]
    return scale * rows[..., 4 : 4 + n_vocab].astype(np.float32) + floor


def kld_logprobs(rows: np.ndarray, n_vocab: int) -> np.ndarray:
    """``read_kld_base``'s rows -> log probabilities over the tokens the file resolves (those in
    the 16-nat window), -inf for the rest: reading those as the window's bottom would give them
    up to 1.4 % of the probability (128K tokens at e^-16 of the largest), and ``compare``
    excludes tokens either side leaves unresolved."""

    vals = rows[..., 4 : 4 + n_vocab]
    return np.where(vals > 0, kld_values(rows, n_vocab), -np.inf).astype(np.float32)


def kld_top1(rows: np.ndarray, n_vocab: int) -> list[list[int]]:
    """Per position, the tokens of the largest stored value (more than one where 16-bit
    rounding tied them)."""

    vals = rows[..., 4 : 4 + n_vocab].reshape(-1, n_vocab)
    best = vals.max(axis=-1, keepdims=True)
    return [np.flatnonzero(v == b[0]).tolist() for v, b in zip(vals, best, strict=True)]


# ---------------------------------------------------------------------------------- check
# llama-perplexity resolves the tokens whose log probability lies within 16 nats of the
# largest; every comparison keeps to the tokens within that window on both sides.
WINDOW = 16.0


def windowed(x: np.ndarray) -> np.ndarray:
    """A block of log probabilities with the tokens ``WINDOW`` nats or more below each
    position's largest set to -inf, as llama-perplexity's file leaves them unresolved."""
    return np.where(x > x.max(axis=-1, keepdims=True) - WINDOW, x, -np.inf)


def normalized(x: np.ndarray) -> np.ndarray:
    """A block of log probabilities renormalized over the tokens each position resolves."""
    top = x.max(axis=-1, keepdims=True)
    return x - (top + np.log(np.exp(x - top).sum(axis=-1, keepdims=True)))


def common_support(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two blocks of log probabilities (float64) restricted to the tokens both resolve (finite
    in both: llama-perplexity's file leaves the tokens below its window unresolved) and each
    renormalized over them.  Renormalizing both makes a rounding error of the stored values a
    second-order term of the KL divergence (half the variance of the error, about 2e-9 for the
    file's 16 / 65535-nat steps); without it the first-order term would dominate."""
    both = np.isfinite(a) & np.isfinite(b)
    return normalized(np.where(both, a, -np.inf)), normalized(
        np.where(both, b, -np.inf)
    )


def outside(x: np.ndarray, both: np.ndarray) -> np.ndarray:
    """Per position, the probability a block of log probabilities ``x`` puts on the tokens it
    resolves outside ``both`` (the common support), over the tokens it resolves."""
    top = x.max(axis=-1, keepdims=True)
    p = np.exp(np.where(np.isfinite(x), x - top, -np.inf))
    return np.where(both, 0.0, p).sum(-1) / p.sum(-1)


def invalid_rows(x: np.ndarray) -> np.ndarray:
    """Per position of a block of log probabilities: a NaN, a +inf, or nothing resolved."""
    return np.isnan(x).any(-1) | np.isposinf(x).any(-1) | ~np.isfinite(x).any(-1)


def compare_rows(
    lp: np.ndarray, ref: np.ndarray, n_vocab: int | None = None, window: bool = True
) -> tuple[dict[str, Any], np.ndarray]:
    """``compare``, with its mask of invalid positions."""
    n_vocab = n_vocab or min(lp.shape[1], ref.shape[1])
    kl, agree, out, invalid = [], [], [], []
    for i in range(0, len(lp), 64):
        a = lp[i : i + 64, :n_vocab].astype(np.float64)
        b = ref[i : i + 64, :n_vocab].astype(np.float64)
        bad = invalid_rows(a) | invalid_rows(b)
        if not window:
            bad |= (np.isfinite(b) & ~np.isfinite(a)).any(-1)
        a, b = np.where(bad[:, None], 0.0, a), np.where(bad[:, None], 0.0, b)
        agree.append((a.argmax(-1) == b.argmax(-1)) & ~bad)
        if window:
            a, b = windowed(a), windowed(b)
        both = np.isfinite(a) & np.isfinite(b)
        bad |= ~both.any(-1)
        # Rows without a common support give -inf - -inf; they are invalid.
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.maximum(outside(a, both), outside(b, both))[~bad])
            if window:
                a, b = common_support(a, b)
            else:  # each side over its own tokens: the KL over every token
                a, b = normalized(a), normalized(b)
            terms = np.where(np.isfinite(b), np.exp(b) * (b - a), 0.0)
        kl.append(terms.sum(-1).clip(min=0)[~bad])
        invalid.append(bad)
    kls, outs = np.concatenate(kl), np.concatenate(out)
    top1, bad = np.concatenate(agree), np.concatenate(invalid)

    def stat(x: np.ndarray, f: Callable[[np.ndarray], Any]) -> float | None:
        return float(f(x)) if len(x) else None

    got = {
        "top1": float(top1.mean()),
        "kl_mean": stat(kls, np.mean),
        "kl_max": stat(kls, np.max),
        "outside_mean": stat(outs, np.mean),
        "outside_max": stat(outs, np.max),
        "invalid": int(bad.sum()),
    }
    return got, bad


def compare(
    lp: np.ndarray, ref: np.ndarray, n_vocab: int | None = None, window: bool = True
) -> dict[str, Any]:
    """Log probabilities ``lp`` against ``ref`` [positions, vocabulary] over the first
    ``n_vocab`` ids (by default the ids both know; vocabularies padded differently compare over
    those), in blocks of positions (float64): top-1 agreement (of the full rows); KL(ref || lp)
    per position, mean and max, over the tokens both resolve within the ``WINDOW``, each side
    renormalized over them (``common_support``; ``window=False``: every token, each side over
    its own, a token ``lp`` rules out that ``ref`` resolves making the position invalid); and
    the probability either side puts on tokens outside the tokens both resolve
    (``outside_mean``, ``outside_max``), which the window's KL cannot see.  A position with a
    NaN or +inf, nothing resolved or no common support is ``invalid``: a top-1 disagreement,
    left out of the KL and outside means (None when no position is valid)."""
    return compare_rows(lp, ref, n_vocab, window)[0]


def compare_float32(
    lp: np.ndarray, ref: np.ndarray, n_vocab: int | None = None
) -> dict[str, Any]:
    """``compare`` of two full float32 arrays, with the KL over every token beside it
    (``kl_mean_all``, ``kl_max_all``): the window's estimator against the plain one.  A position
    either comparison finds invalid counts once."""
    got, bad = compare_rows(lp, ref, n_vocab)
    every, bad_every = compare_rows(lp, ref, n_vocab, window=False)
    return {
        **got,
        "kl_mean_all": every["kl_mean"],
        "kl_max_all": every["kl_max"],
        "invalid": int((bad | bad_every).sum()),
    }


def top1_agreement(rows: np.ndarray, allowed: list[list[int]]) -> list[bool]:
    """Per position, whether the top token of ``rows`` (log probabilities) is one of the
    reference's ``allowed`` top tokens; a row with a NaN, an infinity or nothing resolved agrees
    with nothing."""
    best, valid = np.nan_to_num(rows).argmax(-1), ~invalid_rows(rows)
    return [
        bool(ok) and int(t) in ids
        for t, ok, ids in zip(best, valid, allowed, strict=True)
    ]


def reference_logprobs(ref: dict[str, Any]) -> tuple[np.ndarray, list[list[int]]]:
    """The reference engine's log probabilities on one path (``ref``: the path's record)
    [positions, vocabulary] and, per position, its top-1 tokens."""

    if ref["format"] == "kld":
        _, rows, file_vocab = read_kld_base(Path(ref["logprobs"]))
        flat = rows.reshape(-1, rows.shape[-1])
        return kld_logprobs(flat, file_vocab), kld_top1(flat, file_vocab)
    lp = np.load(ref["logprobs"])
    return lp, [[int(t)] for t in lp.argmax(-1)]


def check(
    eng: Helion, ref: dict[str, Any], dense: dict[str, Any], text: Path
) -> dict[str, Any]:
    """On each path (``PATHS``), Helion's log probabilities over the reference's windows against
    the reference engine's on the same path (top-1 agreement) and the dense fp32 reference's
    (top-1, KL), and the reference engine's against the dense one's; mlx-lm's with its model in
    float32 against the dense one's; whether all of them ran the same token ids; the reference
    engine's stepped check; the decode parts (``PARTS``) against the dense one's; and the
    largest input of Helion's linears over the prefill path's forward and the parts' fills of
    more than 16 tokens (``linear_inputs``)."""

    chunks = chunk_inputs(ref["tokens"], ref["bos"])
    digest = chunks_digest(chunks)
    dense_lp = np.load(dense["logprobs"])
    # The prefill path's forward, and the decode parts' fills of more than 16 tokens below, are
    # the check's forwards with more than 16 rows (``LINEAR_INPUT_LIMIT``).
    inputs = eng.linear_inputs()
    with inputs.watch():
        prefill = eng.logprobs(chunks)
    fills = eng.linear_inputs()
    mine = {"prefill": prefill, "decode": eng.stepped_logprobs(chunks)}
    paths = {}
    # The ids every engine knows (vocabularies padded differently compare over those).
    n_vocab = min(dense_lp.shape[1], *(lp.shape[1] for lp in mine.values()))
    for path in PATHS:
        ref_lp, ref_top1 = reference_logprobs(ref["paths"][path])
        n_vocab = min(n_vocab, ref_lp.shape[1])
        agree = top1_agreement(mine[path][:, :n_vocab], ref_top1)
        stored = ref["paths"][path]["format"] == "kld"
        paths[path] = {
            "positions": len(agree),
            "helion_vs_reference_top1": sum(agree) / len(agree),
            "helion_vs_dense": compare_float32(mine[path], dense_lp, n_vocab),
            "reference_vs_dense": (compare if stored else compare_float32)(
                ref_lp, dense_lp, n_vocab
            ),
        }
        del ref_lp
    float32 = None
    if ref.get("float32"):
        float32 = {
            **compare_float32(np.load(ref["float32"]["logprobs"]), dense_lp, n_vocab),
            # Parameter arrays per dtype after the cast (packed weights stay uint32).
            "param_dtypes": ref["float32"]["param_dtypes"],
        }
    ids = text_ids(
        eng.encode, text, max(p["depth"] + p["steps"] for p in PARTS.values())
    )
    parts = {}
    for name, p in PARTS.items():
        d, n = p["depth"], p["steps"]
        theirs = np.load(dense[name]["logprobs"])
        if "sizes" in p:
            # Per size, every position's logits and the last one's as timed, each compared
            # with the dense rows of its positions.
            steps = np.concatenate(
                [
                    eng.verify_logprobs(ids, d, t, keep, fills)
                    for t in p["sizes"]
                    for keep in (t, 1)
                ]
            )
            theirs = np.concatenate(
                [theirs[t - keep : t] for t in p["sizes"] for keep in (t, 1)]
            )
        else:
            steps = eng.teacher_forced(ids[:d], ids[d : d + n], fills)
        parts[name] = {
            **p,
            "tokens_identical": chunks_digest([ids[: d + n]])
            == dense[name]["tokens_sha256"],
            "helion_vs_dense": compare_float32(steps, theirs, n_vocab),
        }
    return {
        "positions": paths["prefill"]["positions"],
        "tokens_identical": digest == ref["chunks_sha256"] == dense["chunks_sha256"],
        "chunks_sha256": digest,
        "n_vocab": n_vocab,
        "paths": paths,
        "reference_stepped": ref.get("stepped"),
        "reference_float32_vs_dense": float32,
        "linear_inputs": linear_inputs_record(
            inputs, fills, float16_operands(eng.c, str(eng.model.dtype))
        ),
        **parts,
    }


# --------------------------------------------------------------------------------- phases
def verify_block(
    prepare: Callable[[int], object] | None,
    run: Callable[[int, object], None],
    rollback: Callable[[int], None] | None,
    sizes: list[int],
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None,
) -> dict[str, Any]:
    """The verify sizes timed cooled, as a verify-only run (``--verify-only``) times them: each
    size's forward once untimed, then the cooldown, then one untimed forward of the first size
    (it brings the GPU's clock up from idle at the cost of a short forward's heat), then every
    size's ``reps`` timed forwards back to back in ``sizes``' order, so that no timed forward
    runs on the heat of its engine's cache fill or untimed forwards.  Each forward:
    ``prepare(n)`` makes its cache (Transformers: a copy of the filled cache, synchronized;
    None: no preparation), ``run(n, cache)`` runs it and waits for its result, the only timed
    part, and ``rollback(n)`` returns the cache to its filled depth (mlx-lm; None: nothing to
    undo).  Returns the cooldown's record and, unless it gave up, per size the timed seconds
    and their wall-clock spans."""

    def untimed(n: int) -> None:
        run(n, prepare(n) if prepare is not None else None)
        if rollback is not None:
            rollback(n)

    for n in sizes:
        untimed(n)
    cooled = cool() if cool is not None else None
    if cooled is not None and not cooled["cooled"]:
        return {"cooldown": cooled}
    untimed(sizes[0])
    out: dict[int, dict[str, list[Any]]] = {}
    for n in sizes:
        seconds: list[float] = []
        spans: list[list[float]] = []
        for _ in range(reps):
            cache = prepare(n) if prepare is not None else None
            t0 = time.perf_counter()
            run(n, cache)
            s = time.perf_counter() - t0
            end = time.time()
            if rollback is not None:
                rollback(n)
            seconds.append(s)
            spans.append([end - s, end])
        out[n] = {"seconds": seconds, "spans": spans}
    return {"cooldown": cooled, "sizes": out}


def timed_reps(
    run: Callable[[], float],
    reps: int,
    tokens: int,
    warm: int = 1,
    pacing: Pacing | None = None,
) -> dict[str, Any]:
    """``warm`` untimed repetitions (compiles, conditions the GPU), then ``reps`` timed ones,
    back to back but for ``pacing``'s cooldowns (``Pacing``: which repetitions are timed).  The
    summary's ``spans`` are the timed parts' wall-clock spans (a repetition's time is taken at
    its end, after any untimed fill: the span is the time it returns, back to when it returns
    minus that time), which the driver's monitor describes the machine over."""
    if pacing is not None:
        pacing.timed = False
    for _ in range(warm):
        run()
    seconds, spans = [], []
    for i in range(reps):
        if pacing is not None:
            pacing.timed, pacing.rep = True, i
        s = run()
        end = time.time()
        seconds.append(s)
        spans.append([end - s, end])
    return {**summarize_reps(seconds, tokens), "spans": spans}


def measure_verify_cooled(
    engine: Transformers | MlxLm,
    ids: list[int],
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """A verify-only run's measurements (``--verify-only``): the verify sizes alone, timed
    cooled (``verify_block``), each in the same record form as ``measure``'s, with
    ``verify_cooled`` set.  A cooldown that gave up ends them, its record in the first size's
    ``cooldown``."""
    (block,) = [b for b in blocks() if b[0]["phase"] == "verify"]
    depths = {b["depth"] for b in block}
    assert len(depths) == 1, "the verify sizes share one cache depth"
    got = engine.verify_cooled(
        ids, depths.pop(), [b["tokens"] for b in block], reps, cool
    )
    if "sizes" not in got:
        return {key(block[0]): {"cooldown": got["cooldown"]}}
    return {
        key(b): {
            **summarize_reps(got["sizes"][b["tokens"]]["seconds"], b["tokens"]),
            "spans": got["sizes"][b["tokens"]]["spans"],
            "cooldown": got["cooldown"],
            "verify_cooled": True,
        }
        for b in block
    }


def measure_prefill_cooled(
    engine: Transformers | MlxLm,
    ids: list[int],
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
    depth: int = 0,
) -> dict[str, Any]:
    """A prefill-only run's measurement (``--prefill-only``): the prefill alone, timed on a
    cooled GPU with its clock up.  Its full-size work (``depth`` context tokens, then the
    prompt) runs once untimed (compiles, allocation, first calls), and so does the clock-up
    burst's set-up (``burst_ready``).  Each of ``reps`` timed repetitions then fills the
    context into a kept cache, untimed, waits for its own cooldown (``cool``), brings the
    GPU's clock up with ``pins.CLOCK_UP_S`` seconds of dense float16 matmuls (``burst``: the
    same matrix shape, dtype and length for every Transformers and mlx-lm engine, whatever
    its speed or shapes; llama.cpp's clock-up is its own fill,
    ``llama_bench_prefill_cooled``) and times the prompt on the kept cache right after
    (``prompt_on``).  The record keeps ``measure``'s form, with ``prefill_cooled`` and
    ``depth`` set, every cooldown in ``cooldowns`` (the first also in ``cooldown``) and every
    burst's seconds, span and end P-state (the mean over its last ``BURST_END_S``, read around
    that part alone) in ``clock_ups``.  A cooldown that gave up ends it, its record in
    ``cooldown``."""
    (block,) = [b for b in blocks() if b[0]["phase"] == "prefill"]
    (m,) = block
    label = key(m)
    assert len(ids) >= depth + m["tokens"], (
        f"{len(ids)} ids hold no {m['tokens']}-token prompt after {depth} tokens"
    )
    engine.pacing = None
    x = ids[: depth + m["tokens"]]
    engine.prefill_at(x, depth)
    engine.burst_ready()
    # The engine's own GPU reader for the burst's end (as ``Cooldown``'s: without one, the
    # end has no reading, and the post-check runs the unit again).
    gpu = None
    with contextlib.suppress(OSError, RuntimeError):
        gpu = monitor.GpuState()
    seconds: list[float] = []
    spans: list[list[float]] = []
    cooldowns: list[dict[str, Any]] = []
    clock_ups: list[dict[str, Any]] = []
    for _ in range(reps):
        cache = engine.fill_context(x[:depth])
        cooled = cool() if cool is not None else None
        if cooled is not None:
            cooldowns.append(cooled)
            if not cooled["cooled"]:
                return {label: {"cooldown": cooled, "cooldowns": cooldowns}}
        head = engine.burst(pins.CLOCK_UP_S - BURST_END_S)
        # A failed take before the tail would leave the reading's baseline earlier: no
        # reading then.
        base = gpu.take() if gpu is not None and gpu.ok else None
        tail = engine.burst(BURST_END_S)
        read = (
            monitor.gpu_sample(time.time(), gpu.take())
            if gpu is not None and base is not None
            else None
        )
        burst = [head[0], tail[1]]
        s = engine.prompt_on(cache, x[depth:])
        end = time.time()
        seconds.append(s)
        spans.append([end - s, end])
        clock_ups.append(
            {
                "seconds": burst[1] - burst[0],
                "span": burst,
                # The mean P-state over the burst's last BURST_END_S, read around it alone.
                "end_pstate": read[4] if read and read[3] > 0 else None,
            }
        )
    return {
        label: {
            **summarize_reps(seconds, m["tokens"]),
            "spans": spans,
            "cooldown": cooldowns[0] if cooldowns else None,
            "cooldowns": cooldowns,
            "clock_ups": clock_ups,
            "prefill_cooled": True,
            "depth": depth,
        }
    }


def measure(
    engine: Transformers | MlxLm,
    ids: list[int],
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Every measurement and mode in turn (``timed_reps``), a cooldown (``cool``; its record in
    each measurement's ``cooldown``) before each decode mode, before the verify sizes together
    and before prefill, as llama-bench's invocations run them (``blocks``), and within a prefill
    or verify measurement before a timed forward that follows a long one (``Pacing``; its record
    in the measurement's ``long_forward``).  Each decode mode runs ``pins.DECODE_WARM`` untimed
    repetitions before its timed ones, the others one.  A measurement's untimed fill is part of
    it, after the cooldown.  A cooldown that gave up ends the measurements: the unit is spoiled
    anyway (its record holds that cooldown alone)."""
    runs: list[list[tuple[str, Callable[[], float], int, int]]] = []
    for block in blocks():
        m = block[0]
        if m["phase"] == "decode":
            depth, steps = m["depth"], m["tokens"]
            runs.extend(
                [
                    (
                        key(m, mode),
                        partial(run, ids, depth, steps),
                        steps,
                        pins.DECODE_WARM,
                    )
                ]
                for mode, run in zip(
                    pins.MODES, (engine.decode, engine.own_decode), strict=True
                )
            )
        elif m["phase"] == "verify":
            runs.append(
                [
                    (
                        key(b),
                        partial(engine.verify, ids, b["depth"], b["tokens"]),
                        b["tokens"],
                        1,
                    )
                    for b in block
                ]
            )
        else:
            runs.append(
                [(key(m), partial(engine.prefill, ids[: m["tokens"]]), m["tokens"], 1)]
            )
    decode_labels = {
        key(m, mode)
        for m in pins.MEASUREMENTS
        if m["phase"] == "decode"
        for mode in pins.MODES
    }
    out: dict[str, dict[str, Any]] = {}
    for run_block in runs:
        cooled = cool() if cool is not None else None
        if cooled is not None and not cooled["cooled"]:
            out[run_block[0][0]] = {"cooldown": cooled}
            break
        # Prefill and verify follow the long-forward rule (``Pacing``, one per block); decode
        # does not.
        pacing = None if run_block[0][0] in decode_labels else Pacing(cool)
        for label, run, tokens, warm in run_block:
            engine.decoded.clear()
            if pacing is not None:
                pacing.begin()
            engine.pacing = pacing
            try:
                out[label] = {
                    **timed_reps(run, reps, tokens, warm, pacing),
                    "cooldown": cooled,
                }
            except CooldownGaveUp as gave_up:
                assert pacing is not None
                out[label] = {
                    "cooldown": gave_up.record,
                    "long_forward": pacing.record(),
                }
                return out
            finally:
                engine.pacing = None
            if pacing is not None:
                out[label]["long_forward"] = pacing.record()
            if label in decode_labels:
                # Each timed decode's first greedy tokens (``pins.DECODE_TOKENS_KEPT``), read
                # back after the repetitions, so no timed span holds the readback.
                out[label]["token_ids"] = [read() for read in engine.decoded[-reps:]]
    return out


def blocks() -> list[list[pins.Measurement]]:
    """``pins.MEASUREMENTS`` in their order, grouped into what one cooldown precedes: each
    measurement alone, except the verify sizes, which run together (one llama-bench invocation;
    a decode's two modes each get a cooldown of their own in ``measure``)."""
    out: list[list[pins.Measurement]] = []
    for m in pins.MEASUREMENTS:
        if m["phase"] == "verify" and out and out[-1][0]["phase"] == "verify":
            out[-1].append(m)
        else:
            out.append([m])
    return out


def count_tunes() -> list[dict[str, Any]]:
    """Every runtime autotune the hub starts in this process from now on, as ``{"kernel",
    "failed"}``.  Each kernel repository's runtime module (the one with ``Compiler`` and
    ``ConfigTables``) tunes a config-cache miss at ``HELION_HUB_AUTOTUNE_EFFORT``; a search
    that raises falls back to the kernel's default configs without writing a key, which the
    cache's keys (``cache_keys``) would not show."""
    calls: list[dict[str, Any]] = []
    for module in list(sys.modules.values()):
        names = getattr(module, "__dict__", {})
        tune = names.get("autotune")
        if not (callable(tune) and "Compiler" in names and "ConfigTables" in names):
            continue

        def counted(
            kernel: object,
            *args: object,
            _tune: Callable[..., object] = tune,
            **kwargs: object,
        ) -> object:
            entry = {"kernel": str(getattr(kernel, "name", kernel)), "failed": True}
            calls.append(entry)
            result = _tune(kernel, *args, **kwargs)
            entry["failed"] = False
            return result

        setattr(module, "autotune", counted)  # noqa: B010
    return calls


def cache_keys(root: Path) -> dict[str, list[str]]:
    """The hub's tuned-config cache: file -> its keys."""
    keys = {}
    for path in sorted(root.rglob("*.json")):
        try:
            keys[str(path.relative_to(root))] = sorted(json.loads(path.read_text()))
        except (OSError, ValueError):
            keys[str(path.relative_to(root))] = []
    return keys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["helion", "stock", "dense", "llamacpp", "mlxlm"])
    ap.add_argument("phase", choices=["tune", "time", "reference", "dense", "check"])
    ap.add_argument("checkpoint", choices=sorted(pins.CHECKPOINTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    # The GPU cooldown before each timed measurement (Cooldown; 0: none).
    ap.add_argument("--cool-s", type=float, default=0.0)
    ap.add_argument("--cool-cap-s", type=float, default=300.0)
    # A verify-only run's time phase: the verify sizes alone, timed cooled (``verify_block``).
    ap.add_argument("--verify-only", action="store_true")
    # A prefill-only run's time phase: the prefill alone, each timed repetition after its own
    # cooldown of ``--cool-s`` seconds and a clock-up of ``--depth`` context tokens
    # (``measure_prefill_cooled``; llama.cpp: ``llama_bench_prefill_cooled``, whose sleep
    # before each test is the same ``--cool-s``).
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--dense", type=Path)
    args = ap.parse_args(argv)
    c = pins.CHECKPOINTS[args.checkpoint]
    need = max(m["tokens"] + m["depth"] for m in pins.MEASUREMENTS) + 1
    if args.prefill_only:
        # A prefill-only run's prompt follows its context of ``--depth`` tokens.
        need = max(need, args.depth + pins.MEASUREMENTS[-1]["tokens"] + 1)
    n_check = pins.TEXT["n_ctx"] * pins.TEXT["chunks"]
    rec: dict[str, Any] = {
        "engine": args.engine,
        "phase": args.phase,
        "checkpoint": c.name,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": os.getpid(),
    }
    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    side = args.out.with_suffix(".logprobs.npy")
    cool = Cooldown(args.cool_s, args.cool_cap_s) if args.phase == "time" else None
    timing = (
        measure_verify_cooled
        if args.verify_only
        else partial(measure_prefill_cooled, depth=args.depth)
        if args.prefill_only
        else measure
    )
    if (args.engine, args.phase) == ("llamacpp", "time"):
        rec.update(
            llama_bench(
                c,
                args.reps,
                cool,
                verify_only=args.verify_only,
                prefill_delay_s=round(args.cool_s) if args.prefill_only else None,
                prefill_depth=args.depth,
            )
        )
    elif (args.engine, args.phase) == ("llamacpp", "reference"):
        rec.update(llama_reference(c, args.text, args.out))
    elif args.engine == "mlxlm" and args.phase in ("time", "reference"):
        eng = MlxLm(c)
        rec["load_s"] = eng.load_s
        if args.phase == "time":
            rec["measurements"] = timing(
                eng, text_ids(eng.encode, args.text, need), args.reps, cool
            )
        else:
            # Every chunk starts with BOS, as llama-perplexity's do.

            ids = text_ids(eng.encode, args.text, n_check)
            bos = eng.tok.bos_token_id
            chunks = chunk_inputs(ids, bos)
            paths = {}
            for path, run in (
                ("prefill", eng.logprobs),
                ("decode", eng.stepped_logprobs),
            ):
                path_side = args.out.with_suffix(f".{path}.logprobs.npy")
                np.save(path_side, run(chunks))
                paths[path] = {"logprobs": str(path_side), "format": "npy"}
            # A definition check only (not timed, not an accuracy row): mlx-lm's model at
            # float32 precision against the dense reference.
            float32_side = args.out.with_suffix(".float32.logprobs.npy")
            lp, params = eng.float32_logprobs(chunks)
            np.save(float32_side, lp)
            rec.update(
                tokens=ids,
                bos=bos,
                chunks_sha256=chunks_digest(chunks),
                paths=paths,
                stepped=None,
                float32={
                    "logprobs": str(float32_side),
                    "format": "npy",
                    "param_dtypes": params,
                },
            )
    elif (args.engine, args.phase) == ("dense", "dense"):
        ref = json.loads(args.reference.read_text())
        chunks = chunk_inputs(ref["tokens"], ref["bos"])
        eng = Dense(c)
        np.save(side, eng.logprobs(chunks))
        ids = text_ids(
            eng.encode, args.text, max(p["depth"] + p["steps"] for p in PARTS.values())
        )
        rec.update(
            load_s=eng.load_s,
            completed=eng.completed,
            chunks_sha256=chunks_digest(chunks),
            logprobs=str(side),
        )
        for name, p in PARTS.items():
            d, n = p["depth"], p["steps"]
            part_side = args.out.with_suffix(f".{name}.logprobs.npy")
            np.save(part_side, eng.part_logprobs(ids, d, n))
            rec[name] = {
                "tokens_sha256": chunks_digest([ids[: d + n]]),
                "logprobs": str(part_side),
            }
    elif (args.engine, args.phase) == ("stock", "time"):
        eng = Stock(c)
        rec.update(
            load_s=eng.load_s,
            dtype=str(eng.model.dtype),
            stand_in=eng.stand_in,
            completed=eng.completed,
        )
        rec["measurements"] = timing(
            eng, text_ids(eng.encode, args.text, need), args.reps, cool
        )
        # Not when the first cooldown gave up before any forward (the unit is spoiled).
        ran = any("tps_median" in m for m in rec["measurements"].values())
        rec["stock"] = eng.kernel_report() if ran else None
    elif args.engine == "helion" and args.phase in ("tune", "time", "check"):
        cache_root = Path(os.environ["HELION_HUB_CACHE"])
        before = cache_keys(cache_root)
        eng = Helion(c)
        rec.update(
            load_s=eng.load_s,
            helionize_s=eng.helionize_s,
            dtype=str(eng.model.dtype),
            stand_in=eng.stand_in,
            completed=eng.completed,
            linears=eng.linears,
            effort=os.environ.get("HELION_HUB_AUTOTUNE_EFFORT", "none"),
        )
        if args.phase == "check":
            ref = json.loads(args.reference.read_text())
            rec.update(check(eng, ref, json.loads(args.dense.read_text()), args.text))
        else:
            # The tune phase runs what the time phase does (every shape it reaches), once.
            ids = text_ids(eng.encode, args.text, need)
            if args.phase == "time":
                # The activation-range gate from the timing process itself: the largest
                # input of a packed linear over an untimed prefill, before the cooldowns.
                inputs = eng.linear_inputs()
                with inputs.watch():
                    if args.prefill_only:
                        # A prefill-only run's timed workload: the prompt after its context.
                        eng.prefill_at(
                            ids[: args.depth + pins.MEASUREMENTS[-1]["tokens"]],
                            args.depth,
                        )
                    else:
                        eng.prefill(ids[: pins.MEASUREMENTS[-1]["tokens"]])
                rec["linear_inputs"] = linear_inputs_record(
                    inputs,
                    eng.linear_inputs(),
                    float16_operands(c, str(eng.model.dtype)),
                )
            # The tune phase runs every measurement once, in every kind of run, and a
            # prefill-only run's prompt after its context too, so that no shape of the time
            # phase is first reached there.
            rec["measurements"] = (
                measure(eng, ids, 1, cool)
                if args.phase == "tune"
                else timing(eng, ids, args.reps, cool)
            )
            if args.phase == "tune" and args.prefill_only:
                eng.prefill_at(
                    ids[: args.depth + pins.MEASUREMENTS[-1]["tokens"]], args.depth
                )
        after = cache_keys(cache_root)
        added = {
            f: sorted(set(keys) - set(before.get(f, []))) for f, keys in after.items()
        }
        rec["tuned"] = {f: k for f, k in added.items() if k}
        rec["tune_calls"] = list(eng.tune_calls)
        rec["stand_in_calls"] = dict(eng.counts)
        # The Hub kernels the hub kept beside its own (keep_ggml), and the attention.
        rec["loaded_kernels"] = loaded_kernels()
        rec["attn_implementation"] = eng.model.config._attn_implementation
    else:
        raise SystemExit(f"{args.engine} has no {args.phase} phase")
    rec["elapsed_s"] = time.time() - t0
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
