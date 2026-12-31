# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# See linear_kernels.py for the BSD license and notices.

"""M5 Max shape bands and selected Metal configurations (inclusive)."""

from __future__ import annotations

import math

HEADS, GROUPS, HEAD_DIM = 32, 2, 128
HPG = HEADS // GROUPS
#: The attention scale the export passes, which a chain matches exactly: with
#: QK norm the model scales the query before RoPE and attends at SDPA's
#: default 1/sqrt(head_dim).
SCALE = 1.0 / math.sqrt(HEAD_DIM)
WINDOW = 2048
INT32_MAX = 2**31 - 1
# Leave headroom above start + rows for padded 256-key tiles in signed int32
# index arithmetic inside cache_ring_attention_partial.
RING_MAX_START = INT32_MAX - 512
# Keep GROUPS * slots * HEAD_DIM elements addressable with signed int32 indices.
MAX_SLOTS = INT32_MAX // (GROUPS * HEAD_DIM)
# A full layer's last start: below the band edge above the sweep's last
# context, sqrt(128K * 256K).
LAST_START = 185362

PARTIALS = {
    "C": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 2, 0]],
        "num_warps": 4,
        "metal_matmul": "mpp",
    },
    "D": {
        "block_sizes": [1, 16, 256],
        "loop_orders": [[1, 0, 2]],
        "num_warps": 8,
        "metal_matmul": "mpp",
    },
    "E": {
        "block_sizes": [1, 32, 64],
        "loop_orders": [[2, 1, 0]],
        "num_warps": 4,
        "metal_matmul": "mpp",
    },
    "G": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 0, 2]],
        "num_warps": 2,
        "metal_matmul": "mpp",
    },
    "H": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 2, 0]],
        "num_warps": 2,
        "metal_matmul": "mpp",
    },
}
COMBINES = {
    "c2": {
        "block_sizes": [1, 2, 1],
        "num_threads": [1, 16, 0],
        "loop_orders": [[0, 1, 2]],
        "num_warps": 16,
        "pid_type": "flat",
    },
}


# (window, rows, start, partial, chunks, combine)
CHAINS = (
    (0, (10, 64), (11585, LAST_START), "E", 16, "c2"),
    (0, (10, 24), (0, 5791), "C", 8, "c2"),
    (0, (32, 64), (724, 11584), "H", 4, "c2"),
    (0, (1, 5), (724, 2895), "D", 8, "c2"),
    (0, (1, 2), (11585, LAST_START), "C", 64, "c2"),
    (0, (1, 3), (2896, 11584), "D", 16, "c2"),
    (0, (8, 9), (23170, LAST_START), "G", 16, "c2"),
    (0, (5, 5), (23170, LAST_START), "G", 32, "c2"),
    (0, (10, 23), (5792, 11584), "G", 16, "c2"),
    (0, (24, 31), (5792, 11584), "E", 8, "c2"),
    (WINDOW, (10, 31), (724, RING_MAX_START), "G", 8, "c2"),
    (WINDOW, (2, 9), (2040, RING_MAX_START), "D", 12, "c2"),
    (WINDOW, (1, 1), (2896, RING_MAX_START), "D", 12, "c2"),
    (WINDOW, (32, 64), (724, RING_MAX_START), "G", 4, "c2"),
    (WINDOW, (10, 48), (0, 723), "D", 2, "c2"),
    (WINDOW, (2, 2), (0, 2039), "D", 12, "c2"),
)

#: Per range of live keys (inclusive), the chunks the sweep picks there.
LIVES = (
    (64, 1023, 8),
    (1024, 2047, 32),
    (2048, 12287, 64),
    (12288, 1 << 30, 128),
)
PARTIAL = {
    "block_sizes": [16, 32],
    "loop_orders": [[1, 0, 2]],
    "metal_matmul": "mpp",
    "num_warps": 2,
}
COMBINE = {
    "block_sizes": [1, 2],
    "num_threads": [0, 1],
    "num_warps": 4,
    "pid_type": "flat",
}
#: The partial with 64-row tiles of 4 warps: decodes each K and V tile for
#: more rows at long contexts.
WIDE = {
    "block_sizes": [64, 32],
    "loop_orders": [[1, 0, 2]],
    "metal_matmul": "mpp",
    "num_warps": 4,
}
#: The verify's query rows: for each, per range of live keys (inclusive), the
#: chunks and the partial's config.
VERIFY = {
    8: ((8, 4095, 8, PARTIAL), (4096, 65535, 16, PARTIAL), (65536, 1 << 30, 128, WIDE)),
    16: (
        (16, 4095, 8, PARTIAL),
        (4096, 65535, 16, PARTIAL),
        (65536, 1 << 30, 64, WIDE),
    ),
}
