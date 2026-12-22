"""
Pretuned configs for ``dist_moe``: the Helion kernels of Dist-MoE's
expert-parallel MoE layer (``helion.dist_moe.kernels``) on the Helion
CuTe backend.
Backend: explicit per-binding tables (``bindings/<module>.json``)

The initial 362 bindings came from two-rank BF16, MXFP8 and NVFP4 runs
on NVIDIA GB300 (sm103). Those runs recorded 282 search selections, 52
kernel-declared configs and 28 Helion defaults. Subsequent measurements
tuned the G8 MXFP8 W13 projection for smoke and decode inference. The G8 W13
that reads prepared SiTU factors has smoke, decode, upstream and large-batch
presets. At 128 tokens per rank, Helion selected a five-stage schedule in a
full search over six balanced, concentrated and padded rank inputs.
Six input layouts use the W13 that reads an ordinary or clamped SwiGLU
gate factor during smoke, decode and upstream inference. At 128 tokens per
rank, the two upstream layouts reuse their direct G8 configurations, 7
and 8 respectively.
The clamped NVFP4 G8 W13 has a 128-token-per-rank binding.
The BF16 clamped SwiGLU training projection also has a binding for a
compact gather table with one pointer per received row.
At 12,288 tokens per rank, BF16 inference uses the compact table and
takes its unused save offset from the first expert offset. A full search
with peer addresses selected three companion warps and a panel of 16
column tiles on ordinary SwiGLU. The same schedule also won on clamped
SwiGLU, which was held out of the search.
At 8 and 128 tokens per rank, BF16 training streams the W13 and W2
weights in forward and input-gradient projections. Both weight gradients
stream their output stores. The 128-token searches timed each contraction
with the other five in the training sequence.
BF16 training uses programmatic dependent launches for peer row
copies, routing, expert offsets and all three gates. The copy and
routing presets match one pointer per received row.
For inference, GB300 measurements selected five stages for canonical
MXFP8 W13 at 128 tokens per rank and for peer W2 at 8 tokens per rank.
At 8 and 16 tokens per rank, MXFP8 inference uses dependent launches
for canonical W13, the separate gate, G8 W13 with prepared factors
and peer W2. For separate gates this applies to the compact layouts
with one pointer per row of the live atoms, including padding. The
640-entry layouts and direct-gating G8 W13 keep their schedules. At 8
tokens the G8 kernels that read prepared factors use 192-column tiles
and five stages. The canonical and prepared W13 kernels ask L2 to
keep an expert's weights when it owns at least half the rows in the
local prefix and to evict them first otherwise. Idle workers in the
prepared W13 and peer W2 exit before allocating tensor memory.
At 8, 16 and 128 tokens W2 reads routes before the accumulator wait
and uses five, four and six stages respectively.

MXFP8 training enables dependent launches on the one-CTA W13 rows,
peer W2, input-gradient and weight-gradient projections at 8, 16 and
128 tokens. The skipped recomputations keep their original schedules.
At 16 tokens, the weight quantizers, routing, gathers, gates and
column reads also overlap launches. The routing and gather changes
apply to the compact pointer tables. The larger layouts are unchanged.

For BF16 inference at 8 and 128 tokens per rank, streaming the W13 weights
improved the projection and the full step. One additional binding uses five
stages for the W2 projection into peer slots at 16 tokens per rank and 256 features.
At that size, three fused W13 bindings share one configuration for SwiGLU,
clamped SwiGLU and SiTU.
At 16 and 128 tokens per rank, subsequent GB300 measurements selected
dependent launches for NVFP4 requantization and peer W2, removing the
original search override that disabled them.
The MXFP8 and NVFP4 publishers can also write the expert IDs and token
count to a second destination. At 8, 16 and 128 tokens per rank, these
calls use separate schedules selected by full searches on GB300. The
original single-destination layouts retain their existing schedules.

``helion.dist_moe._bindings`` describes the tables.

A call that the tables do not hold (another shape, dtype, layout or alignment
of an argument, another scalar) has no config here: ``autotune_dist_moe``
returns None.

Provides, for the entry dist_moe:
- TABLE: the bindings this file serves (all of the tables')
- binding_dist_moe(kernel, *args): the stored binding of a call of ``kernel``
  (``<module>.<kernel>``) with its complete positional arguments, or None
- autotune_dist_moe(kernel, *args): its config dict, or None
"""

from __future__ import annotations

from helion.dist_moe._bindings import sm103_table

TABLE = sm103_table()
binding_dist_moe = TABLE.find
autotune_dist_moe = TABLE.config
