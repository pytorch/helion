# ruff: noqa: ANN401
"""Streamed CPU references for the large graphs (not a timer).

Five graphs are too large for an eager reference beside two compiled outputs
on a unified-memory Mac (softmax and cross-entropy over 262144 columns,
forward and backward): their outputs are checked a few rows at a time
against an independent CPU evaluation of the same rows of the same inputs,
without a full-size eager forward or CPU clone. ``CASES`` pins each graph's
shape, its kind and the sha256 of its ``repro.py`` and ``shapes.json`` at
better-benchmark's pinned commit: another graph or shape needs a new
reference, not a reused pass label.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any
from typing import Callable

import torch
from torch.utils._pytree import tree_flatten

from .common import graph_path

BF, F32, I64 = torch.bfloat16, torch.float32, torch.int64

CASES = {
    "amax_sum_sum_4325c394b077": (
        "4ac62a08",
        "softmax_stats",
        "6ee3ef3848e81a0a9e2cd5b32565585b716c37f77dba3df476ed0c15b00bf2b7",
        "f62a7651db466a7104ca938ff855574705d2a5f9901e4c212b1b4fff4f21830d",
    ),
    "amax_sum_3aad2361105e": (
        "b899b223",
        "cross_entropy_forward",
        "6a2f6e553a0372f5983cf0c18c6f06c85514381260aae12c9e3410f6315fb267",
        "c3278b93788fcd608f164a437af9d9369797fef0e6fa7e2ff7e0c78ea89d1af9",
    ),
    "amax_sum_7079889cfc04": (
        "4ac62a08",
        "softmax_forward",
        "a70d084e7133090422d1176caedcaf7d0f2aad716a1a38cb8811d4dffcafb11a",
        "e4214f32d3272d66904e8448cedafa001d859e359edb1e109a731be1b0ba4612",
    ),
    "sum_4fd6e4019857": (
        "74d25999",
        "softmax_backward",
        "eefd15e4d333ab03126ba2776aabd8c1446e9dec0ebb33066929d50a7fcad54b",
        "09d67051ec205c1f55a649049c5f77e4285aea80c1092494243ab9dcc62a2a2b",
    ),
    "sum_b2873b4c9052": (
        "ed4a60c9",
        "cross_entropy_backward",
        "87f038ea05276b4e55d338f893cde39baf5edc0db0c24bde361db957a3497a05",
        "ee74f1b7dd8a1f047b25b8f84d2fd23ee4b53b6fecdf49532baa4c3e0ecd2a3d",
    ),
}
WIDE = {"softmax_forward", "softmax_backward", "cross_entropy_backward"}


def _cpu_rows(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return x[start:end].to(device="cpu")


def _stable_exp(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Graph subtraction and exponentiation are FP32. Accumulate FP32 exp
    # values independently in FP64, then round the row total back to FP32.
    x = x.float()
    peak = x.amax(-1, keepdim=True)
    x.sub_(peak)
    exp = x.exp()
    den = exp.sum(-1, keepdim=True, dtype=torch.float64).float()
    return x, peak, exp, den


def _ce_forward(
    labels: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    shifted, _, _, den = _stable_exp(x)
    keep = labels != -100
    if bool((keep & ((labels < 0) | (labels >= x.size(1)))).any()):
        raise ValueError("out-of-range nonignored cross-entropy target")
    row = torch.arange(x.size(0))
    at_target = shifted[row, torch.where(keep, labels, 0)]
    # Selection commutes with the pointwise BF16 conversion; do not replace
    # the graph with F.cross_entropy (different precision/result semantics).
    nll = -(at_target - den.squeeze(1).log()).to(BF)
    return torch.where(keep, nll, 0), ~keep


def _no_check() -> None:
    pass


def compact_reference(
    kind: str,
    args: list[Any],
    rows: int,
    check: Callable[[], None] = _no_check,
) -> tuple[Any, Any]:
    """Build only O(rows-of-input) reference output, plus bounded row scratch."""
    if kind == "softmax_stats":
        maxima, denominators, partials = [], [], []
        for start in range(0, args[0].size(0), rows):
            check()
            _, amax, exp, den = _stable_exp(_cpu_rows(args[0], start, start + rows))
            maxima.append(amax)
            denominators.append(den)
            # Keep the intermediate BF16 rounding. Never sum per-block BF16
            # totals, or replace the total with the mathematical row count.
            prob = exp.div_(den).to(BF)
            partials.append(prob.sum(dtype=torch.float64).item())
            del _, exp, prob
        total = torch.tensor(math.fsum(partials), dtype=BF)
        return (torch.cat(maxima), torch.cat(denominators), total), None
    if kind == "cross_entropy_forward":
        refs, masks = [], []
        for start in range(0, args[1].size(0), rows):
            check()
            ref, ignore = _ce_forward(
                *(_cpu_rows(x, start, start + rows) for x in args)
            )
            refs.append(ref)
            masks.append(ignore)
        return torch.cat(refs), torch.cat(masks)
    raise ValueError(f"not a compact oracle: {kind}")


def _wide_block(
    kind: str, args: list[Any], start: int, end: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BF16 graph values and an FP32 roundoff budget (if cancellation)."""
    x = _cpu_rows(args[0], start, end)
    if kind == "softmax_forward":
        _, _, exp, den = _stable_exp(x)
        return exp.div_(den).to(BF), None
    a, b = (_cpu_rows(t, start, end) for t in args[1:3])
    if kind == "softmax_backward":
        # a and b are independently generated FP32 row inputs, not statistics
        # to be recomputed from x. Round probs to BF16 before using them twice.
        prob = ((x.float() - a).exp_().div_(b)).to(BF).float()
        mul = prob * args[3].cpu().float()
        total = mul.sum(dim=1, keepdim=True, dtype=torch.float64).float()
        # Emulate single-round FP32 FMA with a FP64 product+sum of FP32 inputs.
        # The reduction adds same-sign terms. Keep a small FP32 bound on the
        # operands, not an arbitrary absolute BF16 floor that hides bad zeros.
        product = prob.double() * total.double()
        ref = (mul.double() - product).float().to(BF)
        roundoff = (mul.abs() + product.abs().float()).mul_(8e-6)
        return ref, roundoff
    if kind == "cross_entropy_backward":
        # Preserve two separate FP32 subtractions and the captured BF16
        # log-probability round-trip. Compute the row reduction analytically:
        # at most one nonzero (negative grad) even for default [0,100) labels.
        exp = (x.float().sub_(a).sub_(b)).to(BF).float().exp_()
        labels = _cpu_rows(args[3], start, end)
        valid = (labels != -100) & (labels >= 0) & (labels < x.size(1))
        g = args[4].cpu().float()
        row_sum = torch.where(valid, -g, 0)[:, None]
        prod = exp.mul_(row_sum)
        ref = -prod
        row = torch.arange(x.size(0))[valid]
        col = labels[valid]
        ref[row, col] = -g - prod[row, col]
        # Only the target subtracts two nearly equal terms when exp(logp) is
        # about 1. Off-target and masked zeros receive no extra tolerance.
        roundoff = torch.zeros_like(ref)
        roundoff[row, col] = (g.abs() + prod[row, col].abs()) * 2e-6
        return ref.to(BF), roundoff
    raise ValueError(f"not a wide oracle: {kind}")


@dataclass
class Leaf:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    rtol: float
    atol: float
    n: int = 0
    failures: int = 0
    nonfinite_mismatches: int = 0
    reference_nonfinite: int = 0
    max_abs: float = 0.0
    max_rel_nonzero: float = 0.0
    max_tolerance_ratio: float = 0.0
    max_extra_roundoff: float = 0.0
    first_bad: dict[str, Any] | None = None

    def update(
        self,
        got: Any,
        ref: torch.Tensor,
        offset: int = 0,
        exact_mask: torch.Tensor | None = None,
        extra_atol: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(got, torch.Tensor) or (got.shape, got.dtype) != (
            ref.shape,
            ref.dtype,
        ):
            raise ValueError(
                f"{self.name} block metadata: {getattr(got, 'shape', None)}, "
                f"{getattr(got, 'dtype', None)} vs {ref.shape}, {ref.dtype}"
            )
        q, r = got.detach().cpu().float(), ref.float()
        f = q.isfinite() & r.isfinite()
        same = (q == r) | (q.isnan() & r.isnan())
        delta = (q - r).abs()
        allowed = self.atol + self.rtol * r.abs()
        if extra_atol is not None:
            extra_atol = extra_atol.masked_fill(~extra_atol.isfinite(), 0)
            self.max_extra_roundoff = max(
                self.max_extra_roundoff, extra_atol.max().item()
            )
            allowed.add_(extra_atol)
        if exact_mask is not None:
            allowed.masked_fill_(exact_mask, 0)
        bad_nf = ~(f | same)
        bad = bad_nf | (f & (delta > allowed))
        self.n += r.numel()
        self.failures += int(bad.sum().item())
        self.nonfinite_mismatches += int(bad_nf.sum().item())
        self.reference_nonfinite += int((~r.isfinite()).sum().item())
        self.max_abs = max(self.max_abs, delta.masked_fill(~f, 0).max().item())
        self.max_rel_nonzero = max(
            self.max_rel_nonzero,
            (delta / r.abs()).masked_fill(~(f & (r != 0)), 0).max().item(),
        )
        ratio = (delta / allowed).masked_fill(~f | (delta == 0), 0)
        self.max_tolerance_ratio = max(self.max_tolerance_ratio, ratio.max().item())
        if self.first_bad is None and bool(bad.any()):
            i = int(bad.view(-1).to(torch.uint8).argmax().item())
            self.first_bad = {
                "flat_index": offset + i,
                "got": q.reshape(-1)[i].item(),
                "ref": r.reshape(-1)[i].item(),
            }

    def report(self) -> dict[str, Any]:
        return {**vars(self), "dtype": str(self.dtype), "pass": self.failures == 0}


def _leaves(got: Any, templates: Any) -> list[Any]:
    out, spec = tree_flatten(got)
    _, wanted = tree_flatten(templates)
    if spec != wanted:
        raise ValueError(f"output pytree {spec} != {wanted}")
    return out


def _metadata(x: Any, shape: Any, dtype: torch.dtype, device: str) -> None:
    actual = (
        (tuple(x.shape), x.dtype, x.device.type)
        if isinstance(x, torch.Tensor)
        else type(x)
    )
    if actual != (tuple(shape), dtype, device):
        raise ValueError(f"tensor metadata {actual} != {(tuple(shape), dtype, device)}")


def compare(
    kind: str,
    args: list[Any],
    got: Any,
    rows: int = 8,
    *,
    compact: tuple[Any, Any] | None = None,
    check: Callable[[], None] = _no_check,
) -> list[dict[str, Any]]:
    """Compare an unmodified full-graph output with exact same-input rows."""
    if not (1 <= rows <= 32):
        raise ValueError("rows must be between 1 and 32")
    if kind in WIDE:
        shape = tuple(args[0].shape)
        _metadata(got, shape, BF, args[0].device.type)
        # Generic BF16 atol=0.002 dwarfs a typical softmax probability
        # (~4e-6 here) and could accept an all-zero tensor. No global floor.
        leaf = Leaf(kind, shape, BF, 0.016, 0)
        for start in range(0, shape[0], rows):
            check()
            ref, budget = _wide_block(kind, args, start, start + rows)
            leaf.update(
                got[start : start + rows],
                ref,
                offset=start * shape[1],
                extra_atol=budget,
            )
            del ref, budget
        return [leaf.report()]
    refs, ignore = (
        compact if compact is not None else compact_reference(kind, args, rows, check)
    )
    if kind == "softmax_stats":
        names: tuple[str, ...] = (
            "row_amax",
            "row_shifted_exp_sum",
            "global_sum_after_bf16_round",
        )
        tols: tuple[tuple[float, float], ...] = ((0, 0), (2e-4, 5e-5), (0, 0))
        masks: tuple[Any, ...] = (None, None, None)
    else:
        names = ("target_nll_bf16",)
        tols = ((0.016, 0.002),)
        masks = (ignore,)
    targets = refs if isinstance(refs, tuple) else (refs,)
    out = _leaves(got, refs)
    device = args[0].device.type
    records = []
    for x, ref, name, tol, mask in zip(out, targets, names, tols, masks, strict=True):
        check()
        _metadata(x, ref.shape, ref.dtype, device)
        leaf = Leaf(name, tuple(ref.shape), ref.dtype, *tol)
        leaf.update(x, ref, exact_mask=mask)
        record = leaf.report()
        if ref.ndim == 0:
            record.update(got=x.item(), ref=ref.item())
        if mask is not None:
            record["ignored_targets"] = int(mask.sum().item())
        records.append(record)
    return records


def verify_case(case: str, shape: str) -> tuple[str, list[str]]:
    """The case's kind, after checking that its graph and shapes files are
    the ones the reference was written for."""
    pinned_shape, kind, *expected = CASES[case]
    if shape != pinned_shape:
        raise ValueError(f"{case} pins {pinned_shape}, not {shape}")
    path = graph_path(case).parent
    data = [(path / f).read_bytes() for f in ("repro.py", "shapes.json")]
    if [hashlib.sha256(x).hexdigest() for x in data] != expected:
        raise ValueError(f"graph or shape bytes differ from audited {case}/{shape}")
    return kind, expected
