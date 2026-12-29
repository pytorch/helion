"""MPS event measurements with preallocated rotating inputs and full-output checks."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import os
from statistics import median

from benchmarks.metal import thermal
from benchmarks.metal import timing
from packaging.version import Version
import torch

DEVICE = "Apple M5 Max"
ROTATE = 384 << 20
ROUNDS = 7
EXPECTED = {
    "attention_bf16_global": 90,
    "attention_bf16_swa": 112,
    "attention_int4_global": 27,
    "linear_qkv": 12,
    "linear_o": 12,
    "linear_down": 12,
    "linear_gate_up": 12,
    "linear_lm_head": 13,
}


class Incorrect(AssertionError):
    pass


def key(case: dict) -> str:
    return case["kernel"] + ":" + case["case"]


def verify_inventory(cases: list[dict]) -> None:
    counts = Counter(c["kernel"] for c in cases)
    identifiers = {key(c) for c in cases}
    chains = {c["chain"] for c in cases if c["kernel"].startswith("attention_")}
    expected = {f"B{i:02}" for i in range(16)} | {f"Q{i:02}" for i in range(10)}
    if counts != EXPECTED or len(identifiers) != len(cases) or chains != expected:
        raise ValueError(
            f"Missing or duplicate M5 cases: {counts}, chains={sorted(chains)}"
        )


def check_device() -> None:
    # Same event contract as helion._compiler.metal.autotune. Older PyTorch
    # releases timestamp host callbacks, not GPU command-buffer completion.
    if Version(torch.__version__) < Version("2.15.0"):
        raise RuntimeError("MPS GPU timestamps require PyTorch >= 2.15.0")
    if not torch.backends.mps.is_available() or torch.backends.mps.get_name() != DEVICE:
        raise RuntimeError(f"Expected {DEVICE} with MPS enabled")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Disable MPS CPU fallback")
    if os.environ.get("HELION_INTERPRET", "0") != "0":
        raise RuntimeError("Helion interpreter is not a hardware benchmark")


def compare(
    actual: torch.Tensor, expected: torch.Tensor, tol: float
) -> tuple[float, float]:
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or actual.device != expected.device
    ):
        raise Incorrect(
            f"Output signature: {actual.shape}/{actual.dtype}/{actual.device} vs {expected.shape}/{expected.dtype}/{expected.device}"
        )
    # Use the whole tensor, not a sample of channels. Do reductions on the CPU
    # outside of the event interval to keep the check independent of MPS reductions.
    x, y = actual.cpu().float(), expected.cpu().float()
    delta = (x - y).abs()
    rms = float(y.square().mean().sqrt())
    error = float(delta.square().mean().sqrt()) / max(rms, 1e-8)
    peak = float(delta.max())
    if not (
        math.isfinite(error) and error <= tol and peak <= 12 * tol * max(rms, 1e-8)
    ):
        raise Incorrect(
            f"rel_rms={error:.6g}, max_abs={peak:.6g}, reference_rms={rms:.6g}, tol={tol}"
        )
    return error, peak


def _sample(bank: list, side: int, loops: int) -> timing.Batch:
    def enqueue() -> None:
        for _ in range(loops):
            for pair in bank:
                pair[side]()

    begin = torch.mps.Event(enable_timing=True)
    end = torch.mps.Event(enable_timing=True)
    batch = timing.time_batch(
        enqueue, lambda _: end.synchronize(), (begin, end), len(bank) * loops
    )
    if not math.isfinite(batch.kernel_ms) or batch.kernel_ms <= 0:
        raise RuntimeError(f"Invalid MPS timing: {batch.kernel_ms} ms")
    return batch


def _measure_pairs(
    bank: list, loops: list[int], rounds: int
) -> tuple[list[list[float]], list[list[float]], int, float]:
    """Only keep intact pairs bracketed by nominal thermal readings."""
    samples: list[list[float]] = [[], []]
    enqueue: list[list[float]] = [[], []]
    retries = 0
    cooled = 0.0
    for n in range(rounds):
        while True:
            if thermal.state() == "nominal":
                pair = {i: _sample(bank, i, loops[i]) for i in (n % 2, 1 - n % 2)}
                if thermal.state() == "nominal":
                    for i, sample in pair.items():
                        samples[i].append(sample.kernel_ms * 1000)
                        enqueue[i].append(sample.enqueue_ms * 1000)
                    break
            if retries >= 2:
                raise thermal.Unstable("Repeated thermal pressure during timing")
            retries += 1
            cooled += thermal.cool_down()
            # A cooldown invalidates the warmup, not just the timed pair.
            for i in (0, 1):
                _sample(bank, i, 1)
    return samples, enqueue, retries, cooled


@torch.no_grad()
def measure(case: dict, *, rotate: int = ROTATE, rounds: int = ROUNDS) -> dict:
    seed = int.from_bytes(hashlib.sha256(key(case).encode()).digest()[:4], "big")
    torch.manual_seed(seed)
    count = 1 + math.ceil(rotate / case["bytes"])
    bank = [case["make"]() for _ in range(count)]
    errors = []
    for idx in sorted({0, count // 2, count - 1}):
        fn, ref = bank[idx]
        x, y = fn(), ref()
        if x.device.type != "mps" or y.device.type != "mps":
            raise Incorrect("Result was not computed on MPS")
        errors.append(compare(x, y, case["tol"]))
    torch.mps.synchronize()
    # Prime all buffers and both implementations before sampling. Each sample
    # spans one or more complete rotations, with at least ~5 ms of work.
    waited = thermal.cool_down()
    loops = []
    for side in (0, 1):
        warm = _sample(bank, side, 1).kernel_ms
        loops.append(max(1, min(64, math.ceil(5 / (warm * count)))))
    samples, enqueue, retries, cooled = _measure_pairs(bank, loops, rounds)
    return {
        **{
            k: v
            for k, v in case.items()
            if k in ("case", "kernel", "chain", "baseline", "tol")
        },
        "seed": seed,
        "helion_us": median(samples[0]),
        "base_us": median(samples[1]),
        "samples_us": samples[0],
        "base_samples_us": samples[1],
        "enqueue_us": median(enqueue[0]),
        "base_enqueue_us": median(enqueue[1]),
        "thermal_retries": retries,
        "cooldown_s": waited + cooled,
        "rel_error": max(e[0] for e in errors),
        "max_abs": max(e[1] for e in errors),
        "checks": len(errors),
        "copies": count,
        "intervening_bytes": (count - 1) * case["bytes"],
        "calls_per_sample": [count * n for n in loops],
    }
