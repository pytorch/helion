"""The GPU probe behind Track 4's post-check: the P-state a fixed float16 matmul burst reaches on a
cooled GPU.

``python -m benchmarks.metal.campaign.track4.probe --cool-s S`` waits until the GPU has been idle
for S seconds (``monitor.wait_gpu_idle``), then runs 4096 x 4096 float16 matmuls on MPS for 1.5 s
while it samples the GPU every quarter second (IOReport), and prints JSON: the cooldown, the mean
P-state and power over the burst's first second (``pstate_first_s``, ``power_w_first_s``), over
its last half second, the GPU's clock up (``pstate_last_half_s``: the full-clock level a
prefill-only run's clock-ups are judged by, ``campaign.spoiled``), and over the whole burst.
The driver takes it before the first timing unit, ahead of that unit's gates
(``campaign.probe_level``), and keeps it for the run unless it was not taken on a cool,
uncapped GPU, in which case the next timing unit takes it again: a prefill measurement whose
first second averages more than ``campaign.PROBE_MARGIN`` P-states below the kept probe's
first second is spoiled (a unit judged before a probe is kept has no such check), except in a
prefill-only run, whose clock-ups are judged against the full-clock level instead (and whose
unit is spoiled when no probe is kept).
"""

from __future__ import annotations

import argparse
import json
import threading
import time

from . import monitor

BURST_S = 1.5
SAMPLE_S = 0.25


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cool-s", type=float, required=True)
    ap.add_argument("--cool-cap-s", type=float, default=300.0)
    args = ap.parse_args(argv)
    import torch

    gpu = monitor.GpuState()
    if not gpu.ok:
        print(json.dumps({"error": "no GPU readings"}))
        return 1
    a = torch.randn(4096, 4096, device="mps", dtype=torch.float16)
    torch.mps.synchronize()
    cooled = monitor.wait_gpu_idle(gpu, args.cool_s, args.cool_cap_s)
    samples: list[list[float]] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(SAMPLE_S):
            if s := monitor.gpu_sample(time.time(), gpu.take()):
                samples.append(s)

    gpu.take()
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    t0 = time.time()
    while time.time() - t0 < BURST_S:
        for _ in range(4):
            a @ a
        torch.mps.synchronize()
    stop.set()
    thread.join()
    if s := monitor.gpu_sample(time.time(), gpu.take()):
        samples.append(s)
    rec = {"gpu": samples, "foreign": []}
    first = monitor.window(rec, [[t0, t0 + 1.0]])
    last = monitor.window(rec, [[t0 + BURST_S - 0.5, t0 + BURST_S]])
    whole = monitor.window(rec, [[t0, t0 + BURST_S]])
    print(
        json.dumps(
            {
                "cooldown": cooled,
                "pstate_first_s": first["gpu_mean_pstate"],
                "power_w_first_s": first["gpu_power_w"],
                "capped_s_first_s": first["gpu_capped_s"],
                "pstate_last_half_s": last["gpu_mean_pstate"],
                "capped_s_last_half_s": last["gpu_capped_s"],
                "pstate": whole["gpu_mean_pstate"],
                "power_w": whole["gpu_power_w"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
