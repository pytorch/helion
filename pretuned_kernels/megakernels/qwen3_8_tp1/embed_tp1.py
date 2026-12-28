# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1) token embedding for the verify windows (up to 128
rows): ``out[t] = weight[ids[t]]`` as one Helion gather launch, optionally
written as the 4 hyper-connection streams (SGLang's ``_widen_streams`` cat).

SGLang's ``VocabParallelEmbedding`` at TP1 is ``F.embedding`` (PyTorch's
``indexSelectSmallIndex``): 3.6-4.0 us at 4 rows, 11.3-11.9 us at 16 in situ on
GB300 (stock and sgl-nvidia-mega alike). Each row is 5 KB of the BF16 table;
here every (row, 512-column chunk) is one program.

``main()`` checks the kernel against ``F.embedding`` (bitwise) and times it::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/embed_tp1.py [--check]
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

import helion
import helion.language as hl

CHUNK = 512  # columns per program
MAX_ROWS = 128  # the verify windows of the captured batch sizes (4 rows a request, 32 requests)


@helion.kernel(
    static_shapes=True, config=helion.Config(block_sizes=[1, CHUNK], num_warps=4)
)
def q38_embed(weight, ids, out):
    """``out`` [T, S, H] = ``weight`` [V, H] rows ``ids`` [T], S copies (S = 4: the
    layer stack's input widened into its hyper-connection streams, SGLang's
    ``_widen_streams``)."""
    rows = ids.size(0)
    hidden = weight.size(1)
    streams = out.size(1)
    for tr, tc in hl.tile([rows, hidden]):
        v = weight[ids[tr], tc]
        out[tr, :, tc] = v[:, None, :] * hl.full([tr, streams, tc], 1.0, dtype=v.dtype)
    return out


def run(weight: torch.Tensor, ids: torch.Tensor, streams: int = 1) -> torch.Tensor:
    """[T, streams x H]: the rows, ``streams`` copies side by side."""
    out = torch.empty(
        ids.numel(), streams, weight.size(1), dtype=weight.dtype, device=weight.device
    )
    q38_embed(weight, ids, out)
    return out.view(ids.numel(), streams * weight.size(1))


def correctness_check(verbose: bool = True) -> bool:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    weight = torch.randn(248320, 2560, generator=g, device=dev).to(torch.bfloat16)
    ok = True
    for n in (1, 4, 8, 12, 16, 32, 128):
        ids = torch.randint(0, weight.size(0), (n,), generator=g, device=dev)
        ids[0] = weight.size(0) - 1
        ref = F.embedding(ids, weight)
        same = torch.equal(run(weight, ids), ref)
        wide = torch.equal(
            run(weight, ids, 4), torch.cat([ref for _ in range(4)], dim=-1)
        )
        ok &= same and wide
        if verbose:
            print(
                f"T={n} {'bitwise' if same else 'DIFFERS'}, 4 streams {'bitwise' if wide else 'DIFFERS'}",
                flush=True,
            )
    print(f"q38_embed check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark() -> None:
    from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1

    dev = torch.device("cuda")
    weight = torch.randn(248320, 2560, device=dev).to(torch.bfloat16)
    for n in (4, 8, 16, 32):
        ids = torch.randint(0, weight.size(0), (n,), device=dev)
        out = torch.empty(n, 1, 2560, dtype=torch.bfloat16, device=dev)
        out4 = torch.empty(n, 4, 2560, dtype=torch.bfloat16, device=dev)
        med, mn = hc_tp1.graph_time(lambda i=ids, o=out: q38_embed(weight, i, o), 1, 20)
        wmed, wmn = hc_tp1.graph_time(
            lambda i=ids, o=out4: q38_embed(weight, i, o), 1, 20
        )
        rmed, rmn = hc_tp1.graph_time(lambda i=ids: F.embedding(i, weight), 1, 20)
        cmed, cmn = hc_tp1.graph_time(
            lambda i=ids: torch.cat([F.embedding(i, weight)] * 4, dim=-1), 1, 20
        )
        print(
            f"KERNEL q38_embed T={n} us/launch med {med:.2f} min {mn:.2f}, 4 streams {wmed:.2f} | F.embedding med "
            f"{rmed:.2f} min {rmn:.2f}, + cat {cmed:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("q38_embed differs from F.embedding")
    if "--check" not in sys.argv:
        benchmark()
