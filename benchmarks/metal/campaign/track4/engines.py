"""One engine run of Track 4, in a process of its own:

  python -m benchmarks.metal.campaign.track4.engines ENGINE PHASE CHECKPOINT OUT --text PATH
      [--reps N] [--reference PATH] [--dense PATH]

ENGINE and PHASE:

- ``helion`` (Transformers + Helion): ``tune`` (the hub's runtime autotune over every shape the
  measurements reach), ``time`` (the measurements) or ``check`` (its log probabilities over the
  check's windows, on both paths, against ``--reference`` and ``--dense``);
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
engine, batch 1:

- prefill: the engine's own processing of a prompt of N tokens into an empty cache, computing the
  logits of its last position only: one llama-bench ``pp`` test (outputs the last token's alone);
  Transformers' forward with ``logits_to_keep=1`` (as ``generate`` runs it); mlx-lm's own prompt
  loop (chunks of 2048 tokens that only fill the cache, then the last token);
- decode: 128 greedy tokens after ``depth`` cached tokens, in two modes (``pins.MODES``):
  ``synced``, one token per step, each step synchronized before the next starts, as llama-bench's
  ``tg`` test does (the cache filled untimed, ``FILL_CHUNK`` tokens at a time); and ``own loop``,
  the engine's own generation loop over 128 steps after the same ``depth`` cached tokens,
  filled untimed, and from the same next token, so that every timed step is a one-token
  forward: Transformers' ``generate`` with that cache, mlx-lm's ``stream_generate`` with that
  prompt cache (end-of-sequence tokens ignored, as ``mlx_lm.benchmark`` does), llama-bench's
  ``tg`` (llama.cpp's own loop is the synced one).
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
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
# The check's decode parts: Helion decodes ``steps`` tokens one at a time after filling
# ``depth`` (the paths, and the attention configs' cached-length buckets, of the timed decode
# at depths 0 and 4096), against the dense fp32 reference's forward over the same tokens.
PARTS = {"short": {"depth": 1, "steps": 128}, "deep": {"depth": 4096, "steps": 64}}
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
    return m["label"] if m["phase"] == "prefill" else f"{m['label']}|{mode}"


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
        self, checkpoint: pins.Checkpoint, dtype: torch.dtype | None = None
    ) -> None:
        import torch

        self.torch = torch
        self.c = checkpoint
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
            self.model = AutoModelForCausalLM.from_pretrained(
                str(root), gguf_file=file, device_map="mps"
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

    @staticmethod
    def _cache_of(out: object) -> object:
        return getattr(out, "past_key_values", None) or getattr(out, "cache", None)

    def prefill(self, ids: list[int]) -> float:
        torch = self.torch
        x = torch.tensor([ids], device="mps")
        with torch.inference_mode():
            self.sync()
            t0 = time.perf_counter()
            self.model(x, use_cache=True, logits_to_keep=1)
            self.sync()
            return time.perf_counter() - t0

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
            self.sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                out = self.model(
                    nxt, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cache = self._cache_of(out)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                self.sync()
            return time.perf_counter() - t0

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
            self.model.generate(prompt, **kw)
            self.sync()
            return time.perf_counter() - t0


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

        super().__init__(checkpoint, dtype=torch.float32)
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
            self.model(mx.array(ids[done : done + n])[None], cache=cache)
            mx.eval([c.state for c in cache])
            done += n
            mx.clear_cache()

    def prefill(self, ids: list[int]) -> float:
        mx = self.mx
        cache = self.make_cache(self.model)
        t0 = time.perf_counter()
        self._fill(ids[:-1], cache)
        logits = self.model(mx.array(ids[-1:])[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        return time.perf_counter() - t0

    def decode(self, ids: list[int], depth: int, steps: int) -> float:
        mx = self.mx
        cache = self.make_cache(self.model)
        if depth:
            self._fill(ids[:depth], cache)
        nxt = mx.array(ids[depth : depth + 1])
        mx.eval(nxt)
        t0 = time.perf_counter()
        for _ in range(steps):
            logits = self.model(nxt[None], cache=cache)[:, -1, :]
            nxt = mx.argmax(logits, axis=-1)
            mx.eval(nxt)
        return time.perf_counter() - t0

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
        t0 = time.perf_counter()
        for _ in stream_generate(
            self.model,
            self.tok,
            ids[depth : depth + 1],
            max_tokens=steps,
            prompt_cache=cache,
        ):
            count += 1
        elapsed = time.perf_counter() - t0
        assert count == steps, f"stream_generate yielded {count} tokens"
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


def llama_bench(
    checkpoint: pins.Checkpoint,
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """llama-bench's tests on the GGUF file, ``reps`` repetitions each after its warm-up run: one
    invocation per measurement, in ``pins.MEASUREMENTS``' order, each after the cooldown
    (``cool``; its record in the measurement's ``cooldown``).  A cooldown that gave up ends the
    measurements: the unit is spoiled anyway (its record holds that cooldown alone).  Its decode
    is its own loop, so it stands for both modes.  Each test's ``spans`` are its timed
    repetitions' wall-clock spans (``run_jsonl``)."""
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None, f"{checkpoint.repo} is not downloaded"
    model = str(root / checkpoint.gguf_file)
    binary = str(pins.llama_cpp_dir() / "llama-bench")
    common = [
        binary,
        "-m",
        model,
        *pins.LLAMA_CPP["bench_args"],
        "-r",
        str(reps),
        "-o",
        "jsonl",
        "--progress",
    ]
    runs = [
        [*common, "-p", str(m["tokens"]), "-n", "0", "-d", "0"]
        if m["phase"] == "prefill"
        else [*common, "-p", "0", "-n", str(m["tokens"]), "-d", str(m["depth"])]
        for m in pins.MEASUREMENTS
    ]
    out: dict[str, Any] = {"commands": runs, "measurements": {}}
    for m, cmd in zip(pins.MEASUREMENTS, runs, strict=True):
        cooled = cool() if cool is not None else None
        if cooled is not None and not cooled["cooled"]:
            out["measurements"][key(m, pins.MODES[0])] = {"cooldown": cooled}
            break
        for row, spans in run_jsonl(cmd):
            label = test_label(row)
            seconds = [ns * 1e-9 for ns in row["samples_ns"]]
            summary = {
                **summarize_reps(seconds, row["n_prompt"] or row["n_gen"]),
                "spans": spans,
                "cooldown": cooled,
            }
            if label.startswith("pp"):
                out["measurements"][label] = summary
            else:
                for mode in pins.MODES:
                    out["measurements"][f"{label}|{mode}"] = summary
            out.setdefault(
                "build",
                {
                    k: row.get(k)
                    for k in ("build_commit", "build_number", "backends", "gpu_info")
                },
            )
    return out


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
    """llama-bench's JSON row -> the measurement's label ("pp512", "tg128@4096")."""
    if row["n_prompt"] and not row["n_gen"]:
        label = f"pp{row['n_prompt']}"
    elif row["n_gen"] and not row["n_prompt"]:
        label = f"tg{row['n_gen']}"
    else:
        raise ValueError(f"not a pp or tg test: {row}")
    return label + (f"@{row['n_depth']}" if row.get("n_depth") else "")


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
        steps = eng.teacher_forced(ids[:d], ids[d : d + n], fills)
        theirs = np.load(dense[name]["logprobs"])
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
def timed_reps(run: Callable[[], float], reps: int, tokens: int) -> dict[str, Any]:
    """One untimed repetition (compiles, conditions the GPU), then ``reps`` timed ones.  The
    summary's ``spans`` are the timed parts' wall-clock spans (a repetition's time is taken
    at its end, after any untimed fill: the span is the time it returns, back to when it
    returns minus that time), which the driver's monitor describes the machine over."""
    run()
    seconds, spans = [], []
    for _ in range(reps):
        s = run()
        end = time.time()
        seconds.append(s)
        spans.append([end - s, end])
    return {**summarize_reps(seconds, tokens), "spans": spans}


def measure(
    engine: Helion | MlxLm,
    ids: list[int],
    reps: int,
    cool: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Every measurement and mode, each in turn (``timed_reps``), each after the cooldown
    (``cool``; its record in the measurement's ``cooldown``).  A decode's untimed fill is part
    of its measurement, after the cooldown.  A cooldown that gave up ends the measurements:
    the unit is spoiled anyway (its record holds that cooldown alone)."""
    runs: list[tuple[str, Callable[[], float], int]] = []
    for m in pins.MEASUREMENTS:
        if m["phase"] == "prefill":
            runs.append(
                (key(m), partial(engine.prefill, ids[: m["tokens"]]), m["tokens"])
            )
            continue
        depth, steps = m["depth"], m["tokens"]
        runs += [
            (key(m, "synced"), partial(engine.decode, ids, depth, steps), steps),
            (key(m, "own loop"), partial(engine.own_decode, ids, depth, steps), steps),
        ]
    out: dict[str, dict[str, Any]] = {}
    for label, run, tokens in runs:
        cooled = cool() if cool is not None else None
        if cooled is not None and not cooled["cooled"]:
            out[label] = {"cooldown": cooled}
            break
        out[label] = {**timed_reps(run, reps, tokens), "cooldown": cooled}
    return out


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
    ap.add_argument("engine", choices=["helion", "dense", "llamacpp", "mlxlm"])
    ap.add_argument("phase", choices=["tune", "time", "reference", "dense", "check"])
    ap.add_argument("checkpoint", choices=sorted(pins.CHECKPOINTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    # The GPU cooldown before each timed measurement (Cooldown; 0: none).
    ap.add_argument("--cool-s", type=float, default=0.0)
    ap.add_argument("--cool-cap-s", type=float, default=300.0)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--dense", type=Path)
    args = ap.parse_args(argv)
    c = pins.CHECKPOINTS[args.checkpoint]
    need = max(m["tokens"] + m["depth"] for m in pins.MEASUREMENTS) + 1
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
    if (args.engine, args.phase) == ("llamacpp", "time"):
        rec.update(llama_bench(c, args.reps, cool))
    elif (args.engine, args.phase) == ("llamacpp", "reference"):
        rec.update(llama_reference(c, args.text, args.out))
    elif args.engine == "mlxlm" and args.phase in ("time", "reference"):
        eng = MlxLm(c)
        rec["load_s"] = eng.load_s
        if args.phase == "time":
            rec["measurements"] = measure(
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
            rec["measurements"] = measure(
                eng, ids, 1 if args.phase == "tune" else args.reps, cool
            )
        after = cache_keys(cache_root)
        added = {
            f: sorted(set(keys) - set(before.get(f, []))) for f, keys in after.items()
        }
        rec["tuned"] = {f: k for f, k in added.items() if k}
        rec["stand_in_calls"] = dict(eng.counts)
    else:
        raise SystemExit(f"{args.engine} has no {args.phase} phase")
    rec["elapsed_s"] = time.time() - t0
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
