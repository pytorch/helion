# ruff: noqa: ANN401
"""CPU oracle for the three pinned graphs that draw random numbers (not a
timer).

After run_and_get_code on the unmodified compiled graph, ``check(repro_id,
shape_id, arm, data, got)`` gates the arm (``result['pass']``): it
regenerates the dropout masks from the graph's seed vector with the arm's
Philox stream and checks every other output against an independent CPU
evaluation of the graph on those masks, at most ``block_rows`` rows at a
time.  No cross-backend mask equality is required.

Stream profiles: stock = torch c10/metal/random.h (Philox4x32 with nine
rounds, {high, low} key); Helion = Random123 Philox4x32-10 at hl.rand's
offsets.  Check the generated source again if the torch build or the
graphs' lowering changes.  ``self_test`` runs CPU stand-ins.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
from typing import Callable

import numpy as np
import torch

MEAN = "mean_var_236af0aff0ee"
AMAX = "amax_amax_any_80cdfb3610b6"
SUM = "amax_sum_any_30cded63a2f9"
F32, BF16, BOOL, I64 = torch.float32, torch.bfloat16, torch.bool, torch.int64
SCALE = 1.1111111111111112
ROUNDED = 1.109375
MASK32 = 0xFFFFFFFF
ATT = (32, 12, 512, 512)
ATT3 = (384, 512, 512)
ATTROW = (32, 12, 512, 1)
M = (16, 128, 768)


@dataclass(frozen=True)
class Point:
    shape: str
    inputs: tuple[Any, ...]
    outputs: tuple[Any, ...]
    seed_arg: int
    # (output leaf, seed-vector slot, compare after bf16 conversion)
    masks: tuple[tuple[int, int, bool], ...]
    view_pair: tuple[int, int] | None = None


POINTS = {
    MEAN: Point(
        "4205ff34",
        (((2048, 768), BF16), ((61,), I64), (M, F32), ((768,), F32), ((768,), F32)),
        (
            (M, BOOL),
            (M, BOOL),
            (M, F32),
            ((16, 128, 1), F32),
            (M, F32),
            ((2048, 768), BF16),
        ),
        1,
        ((0, 54, True), (1, 55, False)),
    ),
    AMAX: Point(
        "279c055a",
        ((ATT3, BF16), ((37,), I64)),
        (
            (ATTROW, F32),
            (ATTROW, F32),
            (ATTROW, BOOL),
            (ATTROW, F32),
            (ATT, BOOL),
            (ATT3, BF16),
            (ATT3, BF16),
        ),
        1,
        ((4, 10, True),),
        (5, 6),
    ),
    SUM: Point(
        "8ae0f618",
        ((ATT3, BF16), (ATT, BF16), ((37,), I64)),
        ((ATT, BF16), (ATT, BOOL), (ATT3, BF16), (ATT3, BF16)),
        2,
        ((1, 16, True),),
        (2, 3),
    ),
}


def words(profile: str, seed: int, start: int, end: int) -> np.ndarray:
    """Vectorized uint32/uint64 emulation; also handles high offset words."""
    i = np.arange(start, end, dtype=np.uint64)
    lo, hi = seed & MASK32, (seed >> 32) & MASK32
    if profile == "stock":
        # splitlong is {high, low}; only 9 single_round calls in multiple_rounds(..., 10).
        a, b, c, d, k0, k1, rounds = 0, 0, i >> 32, i & MASK32, hi, lo, 9
    elif profile == "helion":
        a, b, c, d, k0, k1, rounds = i & MASK32, i >> 32, 0, 0, lo, hi, 10
    else:
        raise ValueError(profile)
    for _ in range(rounds):
        p0, p1 = 0xCD9E8D57 * c, 0xD2511F53 * a
        a, b, c, d = (
            (p0 >> 32) ^ b ^ k0,
            p0 & MASK32,
            (p1 >> 32) ^ d ^ k1,
            p1 & MASK32,
        )
        k0, k1 = (k0 + 0x9E3779B9) & MASK32, (k1 + 0xBB67AE85) & MASK32
    assert isinstance(a, np.ndarray)
    return a.astype(np.uint32)


def expected_mask(
    profile: str, seed: int, start: int, end: int, bf16: bool
) -> torch.Tensor:
    w = words(profile, seed, start, end)
    if profile == "stock":
        w &= 0x7FFFFFFF
    else:
        w = np.where(w >= 0x80000000, ~w, w)
    u = torch.from_numpy(w.astype(np.float32) * np.float32(4.6566127342e-10))
    # BF16 threshold itself is 0.10009765625; comparing before that cast is wrong.
    return (u.to(BF16) if bf16 else u) > 0.1


def near(
    a: torch.Tensor, b: torch.Tensor, *, rtol: float = 0.0, atol: float = 0.0
) -> torch.Tensor:
    if a.dtype == BOOL:
        return a == b
    return torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def in_interval(got: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return ((lo <= got) & (got <= hi)) | (lo.isnan() & hi.isnan() & got.isnan())


def bf_dropout(
    x: torch.Tensor, mask: torch.Tensor, coef: float = SCALE
) -> torch.Tensor:
    # Keep IEEE nan handling from multiplication (where(mask, x, 0) is not equivalent).
    return ((x * mask).float() * coef).to(BF16)


def softmax_ref(
    x: torch.Tensor,
    mx: torch.Tensor,
    pre: torch.Tensor | None = None,
    pre_mx: torch.Tensor | None = None,
    finite: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = x - mx
    if pre is not None:
        assert pre_mx is not None and finite is not None
        shifted = torch.where(finite, shifted * 0.125, pre - pre_mx)
    # Canonical subtract happens in FP32; do exp and reduction independently in FP64.
    ex = shifted.double().exp()
    summ = ex.sum(-1, keepdim=True)
    return ex / summ, summ.float()


def bf_bounds(prob: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # 8 ppm covers benign exp/sum/div rounding, not an unconditional bf16-ULP
    # tolerance. Only widen at actual bf16 rounding boundaries of softmax.
    return tuple((prob * (1 + e)).float().to(BF16) for e in (-8e-6, 8e-6))


def consumers(
    case: str, x: tuple[Any, ...], out: Any, coef: float
) -> dict[int, torch.Tensor]:
    """Independently check every non-mask output on flat row blocks."""
    if case == MEAN:
        residual, direct, weight, bias = x
        m0, m1 = out[:2]
        y = m1 * (direct + bf_dropout(residual, m0, coef).float()) * SCALE
        yd = y.double()
        mean = yd.mean(-1, keepdim=True)
        centered = (yd - mean).float()
        std = yd.var(-1, correction=1, keepdim=True).sqrt().float()
        norm = (weight * centered / (std + 1e-6) + bias).to(BF16)
        return {
            2: near(out[2], y, rtol=2e-6, atol=2e-7),
            3: near(out[3], std, rtol=8e-6, atol=2e-7),
            4: near(out[4], centered, rtol=3e-6, atol=2e-6),
            5: near(out[5].float(), norm.float(), rtol=0.008, atol=4e-6),
        }
    if case == AMAX:
        (logits,) = x
        z = logits.float()
        pre = (logits * 0.125).float()
        mx, pre_mx = z.amax(-1, keepdim=True), pre.amax(-1, keepdim=True)
        finite = pre.isfinite().all(-1, keepdim=True)
        prob, ex_sum = softmax_ref(z, mx, pre, pre_mx, finite)
        low, high = (bf_dropout(u, out[4], coef) for u in bf_bounds(prob))
        return {
            0: near(out[0], mx),
            1: near(out[1], pre_mx),
            2: near(out[2], finite),
            3: near(out[3], ex_sum, rtol=8e-6, atol=2e-7),
            5: in_interval(out[5], low, high),
            6: in_interval(out[6], low, high),
        }
    logits, fallback = x
    z = logits.float()
    prob, _ = softmax_ref(z, z.amax(-1, keepdim=True))
    all_neginf = (logits == -math.inf).all(-1, keepdim=True)
    lo, hi = (torch.where(all_neginf, fallback, u) for u in bf_bounds(prob))
    # `where` is already independently vetted. Condition on its realized bf16
    # value to test the next two consumers exactly, even at a softmax tie.
    dropped = bf_dropout(out[0], out[1], coef)
    return {
        0: in_interval(out[0], lo, hi),
        2: near(out[2], dropped),
        3: near(out[3], dropped),
    }


def blocks(
    case: str,
    nrows: int,
    block_rows: int,
    outs: Callable[[int, int], Any],
    inp: Callable[[int, int], tuple[Any, ...]],
    seeds: list[int],
    arm: str,
    rounded_diagnostic: bool,
) -> dict[str, Any]:
    point = POINTS[case]
    width = 768 if case == MEAN else 512
    profile = "stock" if arm == "stock" else "helion"
    bad = [0] * len(point.outputs)
    first_bad: list[list[int] | None] = [None] * len(bad)
    rounded_bad = None if not rounded_diagnostic else dict.fromkeys(range(len(bad)), 0)
    keeps = dict.fromkeys((leaf for leaf, _, _ in point.masks), 0)
    for start in range(0, nrows, block_rows):
        end = min(nrows, start + block_rows)
        actual = outs(start, end)
        checks = {}
        for leaf, slot, bf16 in point.masks:
            expected = expected_mask(
                profile, seeds[slot], start * width, end * width, bf16
            )
            observed = actual[leaf]
            checks[leaf] = near(observed, expected.view_as(observed))
            keeps[leaf] += observed.sum().item()
        source = inp(start, end)
        checks.update(consumers(case, source, actual, SCALE))
        if set(checks) != set(range(len(bad))):
            raise AssertionError("oracle didn't cover every output")
        for i, ok in checks.items():
            n = int(ok.numel() - ok.sum().item())
            bad[i] += n
            if n and first_bad[i] is None:
                first_bad[i] = [
                    start + int(x) if j == 0 else int(x)
                    for j, x in enumerate((~ok).nonzero()[0])
                ]
        if rounded_bad is not None:
            for i, ok in consumers(case, source, actual, ROUNDED).items():
                rounded_bad[i] += int(ok.numel() - ok.sum().item())
    return {
        "pass": not any(bad),
        "stream": profile,
        "rows_checked": nrows,
        "bad_elements_by_leaf": bad,
        "first_bad_flat_row_col_by_leaf": first_bad,
        "mask_keep_by_leaf": {i: count / (nrows * width) for i, count in keeps.items()},
        "rounded_coefficient_consumer_bad_elements_diagnostic": rounded_bad,
    }


def validate_meta(label: str, actual: tuple[Any, ...], specs: tuple[Any, ...]) -> None:
    if len(actual) != len(specs):
        raise AssertionError(f"{label}: {len(actual)} leaves, expected {len(specs)}")
    for i, (a, (shape, dtype)) in enumerate(zip(actual, specs, strict=True)):
        if not isinstance(a, torch.Tensor) or a.shape != shape or a.dtype != dtype:
            raise AssertionError(f"{label}[{i}] must be {shape} {dtype}")


@torch.no_grad()
def check(
    case: str,
    shape: str,
    arm: str,
    data: Any,
    got: Any,
    *,
    block_rows: int = 512,
    rounded_diagnostic: bool = False,
) -> dict[str, Any]:
    """Gate a complete pinned shape; metadata errors raise, numeric errors are returned."""
    point = POINTS[case]
    if (
        shape != point.shape
        or arm not in ("stock", "helion", "tuned")
        or block_rows <= 0
    ):
        raise ValueError((case, shape, arm, block_rows))
    data = tuple(data)
    # common.load's inputs end with exactly four non-tensor shape parameters.
    if len(data) == len(point.inputs) + 4 and all(
        not isinstance(a, torch.Tensor) for a in data[-4:]
    ):
        data = data[:-4]
    if not isinstance(got, tuple):
        raise AssertionError("canonical output is a tuple")
    validate_meta("input", data, point.inputs)
    validate_meta("output", got, point.outputs)
    if point.view_pair is not None:
        i, j = point.view_pair
        aliased = torch._C._is_alias_of(got[i], got[j])  # pyrefly: ignore [missing-attribute]
        if tuple(got[j].stride()) != (262144, 1, 512) or not aliased:
            raise AssertionError(
                "returned permute must alias its base with the captured strides"
            )
        got = (*got[:j], got[j].transpose(-1, -2), *got[j + 1 :])
    nrows, width = (2048, 768) if case == MEAN else (196608, 512)
    rows_out = [a.view(nrows, -1) for a in got]
    seeds = data[point.seed_arg].cpu().tolist()
    if case == MEAN:
        act = (data[0].view(nrows, width), data[2].view(nrows, width))
        affine = data[3].cpu(), data[4].cpu()
    else:
        act = tuple(a.view(nrows, width) for a in data[: point.seed_arg])
        affine = ()
    result = blocks(
        case,
        nrows,
        block_rows,
        lambda s, e: tuple(a[s:e].cpu() for a in rows_out),
        lambda s, e: tuple(a[s:e].cpu() for a in act) + affine,
        seeds,
        arm,
        rounded_diagnostic,
    )
    return {"id": case, "shape": shape, "arm": arm, **result}


def standin(
    case: str, profile: str, nrows: int, *, coef: float = SCALE
) -> tuple[tuple[Any, ...], tuple[Any, ...], list[int]]:
    """Exercise checker plumbing with independent ATen CPU stand-ins and edge rows."""
    p = POINTS[case]
    g = torch.Generator().manual_seed(91)
    w = 768 if case == MEAN else 512
    seeds = [-0x4512457812 if i % 2 else 0x12345678FEDC for i in range(61)]
    masks = [
        expected_mask(profile, seeds[s], 0, nrows * w, b).view(nrows, w)
        for _, s, b in p.masks
    ]
    a = torch.randn(nrows, w, generator=g).to(BF16)
    if case == MEAN:
        d = torch.randn(nrows, w, generator=g)
        gain, bias = torch.randn(2, w, generator=g)
        y = (d + ((a * masks[0]) * coef)) * masks[1] * SCALE
        sd = y.var(-1, correction=1, keepdim=True).sqrt()
        centered = y - y.mean(-1, keepdim=True)
        norm = (gain * centered / (sd + 1e-6) + bias).to(BF16)
        return (a, d, gain, bias), (*masks, y, sd, centered, norm), seeds
    a[0].fill_(-math.inf)
    a[1, 4] = -math.inf
    (m,) = masks
    if case == AMAX:
        z, s = a.float(), (a * 0.125).float()
        mx, smx = z.amax(-1, True), s.amax(-1, True)
        finite = s.isfinite().all(-1, True)
        ex = torch.where(finite, (z - mx) * 0.125, s - smx).exp()
        den = ex.sum(-1, True)
        dropped = ((ex / den).to(BF16) * m) * coef
        return (a,), (mx, smx, finite, den, m, dropped, dropped), seeds
    b = torch.randn(nrows, w, generator=g).to(BF16)
    vals = torch.where(
        (a == -math.inf).all(-1, True), b, a.float().softmax(-1).to(BF16)
    )
    dropped = (vals * m) * coef
    return (a, b), (vals, m, dropped, dropped), seeds


def self_test() -> list[dict[str, Any]]:
    """Known-answer tests of both Philox streams, then for every case and
    stream: CPU stand-in outputs pass, and the wrong stream, the stock
    dropout scale rounded to bf16 and a zeroed last output each fail."""
    # Random123 Philox4x32-10 KAT and scalar c10/metal/random.h transcription.
    if words("helion", 0, 0, 1)[0] != 0x6627E8D5:
        raise AssertionError("Helion Philox KAT failed")
    for seed, offset, answer in (
        (0, 0, 0x7028B1C8),
        (-34587, 4096, 0x6E3833B0),
        (0x123456789ABC, 2**32, 0x95B29019),
    ):
        if words("stock", seed, offset, offset + 1)[0] != answer:
            raise AssertionError("stock Philox KAT failed")
    nrows = 259  # several chunks and non-aligned last chunk
    results = []
    for case, p in POINTS.items():
        for arm in ("stock", "helion"):
            x, y, seeds = standin(case, arm, nrows)
            nslice = 2 if case == MEAN else len(x)

            def score(
                outputs: tuple[Any, ...],
                stream: str = arm,
                x: tuple[Any, ...] = x,
                nslice: int = nslice,
                seeds: list[int] = seeds,
                case: str = case,
            ) -> dict[str, Any]:
                return blocks(
                    case,
                    nrows,
                    64,
                    lambda s, e: [t[s:e] for t in outputs],
                    lambda s, e: tuple(t[s:e] for t in x[:nslice]) + x[nslice:],
                    seeds,
                    stream,
                    True,
                )

            good = score(y)
            wrong_stream = score(y, "helion" if arm == "stock" else "stock")
            _, rounded, _ = standin(case, arm, nrows, coef=ROUNDED)
            wrong_coef = score(rounded)
            bad = (*y[:-1], torch.zeros_like(y[-1]))
            wrong_last = score(bad)
            if (
                not good["pass"]
                or wrong_stream["pass"]
                or wrong_coef["pass"]
                or wrong_last["pass"]
                or any(
                    wrong_coef[
                        "rounded_coefficient_consumer_bad_elements_diagnostic"
                    ].values()
                )
            ):
                raise AssertionError(
                    (case, arm, good, wrong_stream, wrong_coef, wrong_last)
                )
            results.append(
                {
                    "id": case,
                    "shape": p.shape,
                    "arm": arm,
                    "tested_rows": nrows,
                    "rounded_coeff_bad_elements": wrong_coef["bad_elements_by_leaf"],
                }
            )
    return results
