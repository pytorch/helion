"""One engine run of Track 4, in a process of its own:

  python -m benchmarks.metal.campaign.track4.engines ENGINE PHASE CHECKPOINT OUT --text PATH
      [--reps N] [--reference PATH] [--dense PATH]

ENGINE and PHASE:

- ``helion`` (Transformers + Helion): ``tune`` (the hub's runtime autotune over every shape the
  measurements reach), ``time`` (the measurements) or ``check`` (its predictions over the check's
  windows against ``--reference`` and ``--dense``);
- ``dense`` (the dense fp32 reference: the checkpoint in Transformers with every quantized
  linear unpacked to float32 and multiplied in float32): ``dense``;
- ``llamacpp`` and ``mlxlm`` (the reference engines): ``time`` or ``reference`` (their log
  probabilities over the check's windows).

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
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable

import numpy as np

from . import pins

if TYPE_CHECKING:
    import torch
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
    ``gguf_archs`` (float32, as transformers loads GGUF), mlx 4-bit checkpoints with the hub's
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
            gguf_archs.pack_tied_lm_head(self.model, str(root / file))
        else:
            from transformers import AutoTokenizer  # pyrefly: ignore[missing-import]
            from transformers_helion_kernels_hub.mlx_checkpoint import (  # pyrefly: ignore[missing-import]
                load_mlx,
            )

            self.stand_in = False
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
        """Log probabilities (float32) at every chunk's scored positions, each chunk through a
        fresh cache: [positions, vocabulary], as a NumPy array."""
        torch = self.torch
        rows = scored_rows()
        out = []
        with torch.inference_mode():
            for chunk in chunks:
                logits = self.model(
                    torch.tensor([chunk], device="mps"), use_cache=True
                ).logits[0]
                lp = torch.log_softmax(logits[rows.start : rows.stop].float(), dim=-1)
                out.append(lp.cpu())
        return torch.cat(out).numpy()


class Helion(Transformers):
    """Transformers + Helion: the hub's ``helionize()`` with its defaults (Helion's linears,
    MLPs, norms, attention and gated delta net; the in-place KV cache; float16 KV for float32
    models)."""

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

    def linear_report(self) -> dict[str, Any]:
        """Which linears Helion's kernels compute: every packed linear's forward must be the
        hub's, and the packed linears must hold nearly all linear parameters (a model that
        loaded dense holds none)."""
        import torch.nn as nn

        if self.c.panel == "gguf":
            from transformers.integrations.gguf.utils import (  # pyrefly: ignore[missing-import]
                GgufLinear as Packed,
            )
        else:
            from transformers.integrations.metal_quantization import (  # pyrefly: ignore[missing-import]
                MetalLinear as Packed,
            )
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

    def teacher_forced(self, prefix: list[int], follow: list[int]) -> np.ndarray:
        """``prefix`` into a fresh cache (``FILL_CHUNK`` tokens at a time), then ``follow`` one
        token per step through the cache, as the timed decode runs: the log probabilities of
        each step [len(follow), vocabulary]."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            cache = None
            for start in range(0, len(prefix), FILL_CHUNK):
                step = torch.tensor([prefix[start : start + FILL_CHUNK]], device="mps")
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

    def decode_logprobs(self, chunks: list[list[int]]) -> np.ndarray:
        """Log probabilities at every chunk's scored positions, decoded one token per step
        after the chunk's first half: [positions, vocabulary]."""

        rows = scored_rows()
        return np.concatenate(
            [
                self.teacher_forced(c[: rows.start], c[rows.start : rows.stop])
                for c in chunks
            ]
        )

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


class Dense(Transformers):
    """The dense fp32 reference: the packed model with every quantized linear unpacked to
    float32 when it runs (transformers' own GGUF unpacking; mlx's affine formula) and
    multiplied in float32, the rest of the model in float32: the dense model's function,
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
                GgufLinear,
            )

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


# ---------------------------------------------------------------------------- llama.cpp
def llama_bench(checkpoint: pins.Checkpoint, reps: int) -> dict[str, Any]:
    """llama-bench's tests on the GGUF file, ``reps`` repetitions each after its warm-up run:
    two invocations (prefill at depth 0; decode at depths 0 and 4096).  Its decode is its own
    loop, so it stands for both modes."""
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
        "json",
    ]
    pp = [m for m in pins.MEASUREMENTS if m["phase"] == "prefill"]
    tg = [m for m in pins.MEASUREMENTS if m["phase"] == "decode"]
    runs = [
        [*common, "-p", ",".join(str(m["tokens"]) for m in pp), "-n", "0", "-d", "0"],
        [
            *common,
            "-p",
            "0",
            "-n",
            str(tg[0]["tokens"]),
            "-d",
            ",".join(str(m["depth"]) for m in tg),
        ],
    ]
    out: dict[str, Any] = {"commands": runs, "measurements": {}}
    for cmd in runs:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for row in json.loads(proc.stdout):
            label = test_label(row)
            seconds = [ns * 1e-9 for ns in row["samples_ns"]]
            summary = summarize_reps(seconds, row["n_prompt"] or row["n_gen"])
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


def llama_reference(
    checkpoint: pins.Checkpoint, text: Path, out: Path
) -> dict[str, Any]:
    """llama-perplexity's log probabilities over the check's windows
    (``--kl-divergence-base``, kept beside ``out``); its tokens are the file's own."""
    root = pins.checkpoint_dir(checkpoint)
    assert root is not None
    base = out.with_suffix(".kld")
    cmd = [
        str(pins.llama_cpp_dir() / "llama-perplexity"),
        "-m",
        str(root / checkpoint.gguf_file),
        *pins.LLAMA_CPP["bench_args"],
        "-f",
        str(text),
        "-c",
        str(pins.TEXT["n_ctx"]),
        "--chunks",
        str(pins.TEXT["chunks"]),
        "--kl-divergence-base",
        str(base),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    tokens, _, _ = read_kld_base(base)
    bos = gguf_bos(root / checkpoint.gguf_file, tokens)
    return {
        "command": cmd,
        "tokens": tokens,
        "bos": bos,
        "chunks_sha256": chunks_digest(chunk_inputs(tokens, bos)),
        "logprobs": str(base),
        "format": "kld",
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


def kld_logprobs(rows: np.ndarray, n_vocab: int) -> np.ndarray:
    """``read_kld_base``'s rows of one or more positions -> their log probabilities as
    perplexity.cpp reads them back: scale * value + minimum (values below the 16-nat window
    sit at the minimum)."""

    head = np.ascontiguousarray(rows[..., :4]).view(np.float32)
    scale, floor = head[..., 0:1], head[..., 1:2]
    return scale * rows[..., 4 : 4 + n_vocab].astype(np.float32) + floor


def kld_top1(rows: np.ndarray, n_vocab: int) -> list[list[int]]:
    """Per position, the tokens of the largest stored value (more than one where 16-bit
    rounding tied them)."""

    vals = rows[..., 4 : 4 + n_vocab].reshape(-1, n_vocab)
    best = vals.max(axis=-1, keepdims=True)
    return [np.flatnonzero(v == b[0]).tolist() for v, b in zip(vals, best, strict=True)]


# ---------------------------------------------------------------------------------- check
def renormalized(lp: np.ndarray, n_vocab: int) -> np.ndarray:
    """Log probabilities over the first ``n_vocab`` ids (float64), normalized over them when
    that drops ids (vocabularies padded differently compare over the ids every engine knows).
    An array of exactly ``n_vocab`` ids is left as it is: llama-perplexity's file stores
    values more than 16 nats below the largest at that floor, which renormalizing would
    count as probability mass."""
    head = lp[:, :n_vocab].astype(np.float64)
    if lp.shape[1] == n_vocab:
        return head
    top = head.max(axis=-1, keepdims=True)
    return head - (top + np.log(np.exp(head - top).sum(axis=-1, keepdims=True)))


def compare(lp: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Top-1 agreement of log probabilities ``lp`` with ``ref`` [positions, vocabulary], and
    KL(ref || lp) per position: mean and max."""

    kl = (np.exp(ref) * (ref - lp)).sum(-1).clip(min=0)
    top1 = float((lp.argmax(-1) == ref.argmax(-1)).mean())
    return {"top1": top1, "kl_mean": float(kl.mean()), "kl_max": float(kl.max())}


def reference_logprobs(ref: dict[str, Any]) -> tuple[np.ndarray, list[list[int]]]:
    """The reference engine's log probabilities [positions, vocabulary] and, per position,
    its top-1 tokens."""

    if ref["format"] == "kld":
        _, rows, file_vocab = read_kld_base(Path(ref["logprobs"]))
        flat = rows.reshape(-1, rows.shape[-1])
        return kld_logprobs(flat, file_vocab), kld_top1(flat, file_vocab)
    lp = np.load(ref["logprobs"])
    return lp, [[int(t)] for t in lp.argmax(-1)]


def check(
    eng: Helion, ref: dict[str, Any], dense: dict[str, Any], text: Path
) -> dict[str, Any]:
    """Helion's log probabilities over the reference's windows, decoded one token per step
    after each window's first half, against the reference engine's (top-1 agreement) and the
    dense fp32 reference's (top-1, KL); the reference engine's against the dense one's; whether
    all three ran the same token ids; and the decode parts (``PARTS``) against the dense
    one's."""

    chunks = chunk_inputs(ref["tokens"], ref["bos"])
    digest = chunks_digest(chunks)
    lp = eng.decode_logprobs(chunks)
    dense_lp = np.load(dense["logprobs"])
    ref_lp, ref_top1 = reference_logprobs(ref)
    n_vocab = min(lp.shape[1], dense_lp.shape[1], ref_lp.shape[1])
    lp, dense_lp, ref_lp = (renormalized(x, n_vocab) for x in (lp, dense_lp, ref_lp))
    agree = [
        int(t) in allowed for t, allowed in zip(lp.argmax(-1), ref_top1, strict=True)
    ]
    ids = text_ids(
        eng.encode, text, max(p["depth"] + p["steps"] for p in PARTS.values())
    )
    parts = {}
    for name, p in PARTS.items():
        d, n = p["depth"], p["steps"]
        mine = eng.teacher_forced(ids[:d], ids[d : d + n])
        theirs = np.load(dense[name]["logprobs"])
        parts[name] = {
            **p,
            "tokens_identical": chunks_digest([ids[: d + n]])
            == dense[name]["tokens_sha256"],
            "helion_vs_dense": compare(
                renormalized(mine, n_vocab), renormalized(theirs, n_vocab)
            ),
        }
    return {
        "positions": len(agree),
        "tokens_identical": digest == ref["chunks_sha256"] == dense["chunks_sha256"],
        "chunks_sha256": digest,
        "helion_vs_reference_top1": sum(agree) / len(agree),
        "helion_vs_dense": compare(lp, dense_lp),
        "reference_vs_dense": compare(ref_lp, dense_lp),
        "n_vocab": n_vocab,
        **parts,
    }


# --------------------------------------------------------------------------------- phases
def timed_reps(run: Callable[[], float], reps: int, tokens: int) -> dict[str, Any]:
    """One untimed repetition (compiles, conditions the GPU), then ``reps`` timed ones."""
    run()
    return summarize_reps([run() for _ in range(reps)], tokens)


def measure(engine: Helion | MlxLm, ids: list[int], reps: int) -> dict[str, Any]:
    """Every measurement and mode, each in turn (``timed_reps``)."""
    out = {}
    for m in pins.MEASUREMENTS:
        if m["phase"] == "prefill":
            out[key(m)] = timed_reps(
                partial(engine.prefill, ids[: m["tokens"]]), reps, m["tokens"]
            )
            continue
        depth, steps = m["depth"], m["tokens"]
        out[key(m, "synced")] = timed_reps(
            partial(engine.decode, ids, depth, steps), reps, steps
        )
        out[key(m, "own loop")] = timed_reps(
            partial(engine.own_decode, ids, depth, steps), reps, steps
        )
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
    if (args.engine, args.phase) == ("llamacpp", "time"):
        rec.update(llama_bench(c, args.reps))
    elif (args.engine, args.phase) == ("llamacpp", "reference"):
        rec.update(llama_reference(c, args.text, args.out))
    elif args.engine == "mlxlm" and args.phase in ("time", "reference"):
        eng = MlxLm(c)
        rec["load_s"] = eng.load_s
        if args.phase == "time":
            rec["measurements"] = measure(
                eng, text_ids(eng.encode, args.text, need), args.reps
            )
        else:
            # Every chunk starts with BOS, as llama-perplexity's do.

            ids = text_ids(eng.encode, args.text, n_check)
            bos = eng.tok.bos_token_id
            chunks = chunk_inputs(ids, bos)
            np.save(side, eng.logprobs(chunks))
            rec.update(
                tokens=ids,
                bos=bos,
                chunks_sha256=chunks_digest(chunks),
                logprobs=str(side),
                format="npy",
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
            load_s=eng.load_s, chunks_sha256=chunks_digest(chunks), logprobs=str(side)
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
                eng, ids, 1 if args.phase == "tune" else args.reps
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
