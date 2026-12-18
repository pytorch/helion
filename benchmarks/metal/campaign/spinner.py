"""Keep the GPU clocked during timing, from its own process and queue: one
threadgroup of one SIMD group spinning, until killed (or for argv[1] seconds).
``protocol.Spinner`` runs it beside a cell's timed calls.

argv: seconds [iters_hold [shared_path [iters_handoff]]]

Without a shared file the spinner holds: ~20 ms dispatches back to back,
during the timed calls too. It occupies one SIMD group of one GPU core, which
costs a kernel whose grid fills every core in one wave a second wave.

With a 4-byte shared file the timer picks the regime in byte 2: 0 holds as
above; 1 hands off: short dispatches, paused around each timed call (the
timer sets byte 0; the spinner drains, sets byte 1 and waits until byte 0
clears), so the call starts with every core free, while the smallest kernels
still see the clock drop in that gap. Byte 3 echoes the regime the spinner
runs.
"""

from __future__ import annotations

import mmap
import sys
import time

import torch

SRC = """
kernel void spin(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  float x = float(tid) * 1e-9f;
  for (uint i = 0; i < ITERS; i++) { x = metal::fma(x, 0.9999999f, 1e-7f); }
  if (x == 12345.0f) out[tid] = x;
}
"""
seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
iters_hold = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
shared = sys.argv[3] if len(sys.argv) > 3 else None
iters_handoff = int(sys.argv[4]) if len(sys.argv) > 4 else 500
hold_lib = torch.mps.compile_shader(SRC.replace("ITERS", str(iters_hold)))
short_lib = torch.mps.compile_shader(SRC.replace("ITERS", str(iters_handoff)))
out = torch.empty(32, device="mps")
t0 = time.perf_counter()
hold_lib.spin(out, threads=32, group_size=32)
torch.mps.synchronize()
print(f"spinner dispatch {1e3 * (time.perf_counter() - t0):.3f} ms", flush=True)
deadline = time.time() + seconds
if shared is None:
    while time.time() < deadline:
        hold_lib.spin(out, threads=32, group_size=32)
        hold_lib.spin(out, threads=32, group_size=32)
        torch.mps.synchronize()
else:
    with open(shared, "r+b") as f:
        m = mmap.mmap(f.fileno(), 4)
    while time.time() < deadline:
        mode = m[2]
        if m[3] != mode:
            m[3] = mode
        if mode == 1:
            if m[0]:
                m[1] = 1
                while m[0]:
                    pass
                m[1] = 0
                continue
            short_lib.spin(out, threads=32, group_size=32)
            short_lib.spin(out, threads=32, group_size=32)
        else:
            hold_lib.spin(out, threads=32, group_size=32)
            hold_lib.spin(out, threads=32, group_size=32)
        torch.mps.synchronize()
