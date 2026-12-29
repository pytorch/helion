"""Representative calls after the CUDA prefill swaps in ExecuTorch 66ce9d4f."""

from __future__ import annotations

from dataclasses import dataclass

from pretuned_kernels.bf16_kv_prefill_attention_cute._t_ranges_bf16_kv_prefill_attention_cute_cuda_sm120 import (
    T_RANGES,
)


@dataclass(frozen=True)
class Attention:
    t: int
    history: int
    sliding: bool = False
    segmented: bool = False
    nvfp4: bool = False

    @property
    def name(self) -> str:
        storage = "nvfp4" if self.nvfp4 else "bf16"
        layer = "sliding" if self.sliding else "global"
        layout = "varlen" if self.segmented else "single"
        return f"{storage}_{layer}_{layout}_t{self.t}_h{self.history}"

    @property
    def config(self) -> dict:
        if self.t < (192 if self.sliding else 256):
            raise ValueError("short steps stay on SDPA")
        if self.nvfp4:
            if self.sliding or not self.segmented:
                raise ValueError("only segmented global attention reads NVFP4 directly")
            return {
                "block_sizes": [64, 8],
                "cute_bf16_kv_attn_bn": 32,
                "cute_bf16_kv_attn_rev": True,
                "cute_bf16_kv_attn_warps": 4,
                "cute_bf16_kv_attn_ctas": 2,
                "cute_bf16_kv_attn_tail": 16,
            }
        ranges = T_RANGES[self.sliding, 6143 if self.sliding else 131072, 2]
        return next(c for last, c in ranges if last is None or self.t <= last)


# q4_zpf16_a8.M_RANGE_CONFIGS. The CUDA swap has finer ranges than the
# standalone int4 entries at M=257..1024. Keys are (gated, N or F, K),
# values are (inclusive last M, tile); merge identical adjacent configs.
_A = (32, 64)
_B = (32, 128)
_C = (64, 128)
_D = (128, 64)
_E = (128, 128)
_M_RANGES = {
    (False, 8704, 6656): (
        (64, _A),
        (128, _B),
        (256, _E),
        (448, _C),
        (640, _E),
        (768, _C),
        (None, _E),
    ),
    (False, 6656, 4096): (
        (256, _B),
        (384, _E),
        (448, _B),
        (576, _C),
        (768, _E),
        (1024, _C),
        (None, _E),
    ),
    (False, 6656, 19968): (
        (64, _A),
        (256, _C),
        (384, _E),
        (576, _C),
        (768, _E),
        (1024, _C),
        (None, _E),
    ),
    (False, 202048, 6656): ((64, _B), (None, _E)),
    (True, 19968, 6656): (
        (64, _A),
        (448, _C),
        (512, _D),
        (576, _C),
        (640, _D),
        (None, _C),
    ),
}


@dataclass(frozen=True)
class Linear:
    m: int
    n: int
    k: int
    gated: bool = False
    group_size: int = 256
    static: bool = False

    @property
    def name(self) -> str:
        op = "gate_up" if self.gated else "gemm"
        mode = "static" if self.static else "dynamic"
        return f"q4_zpf16_a8_{op}_{mode}_{self.m}x{self.n}x{self.k}_g{self.group_size}"

    @property
    def config(self) -> dict | None:
        if self.static:
            return None  # default config for this shape, no search
        if self.m < 2 or self.group_size != 256:
            raise ValueError("dynamic prefill requires M >= 2 and group size 256")
        ranges = _M_RANGES[self.gated, self.n, self.k]
        tile = next(size for last, size in ranges if last is None or self.m <= last)
        return {
            "block_sizes": list(tile),
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4 if tile[0] == 32 else 8,
            "cute_mma_dag_stages": 3 if tile == _A else 2,
            "cute_mma_dag_slot_release": "barrier" if tile[0] == 32 else "mbarrier",
            "cute_mma_dag_unroll": 2 if tile == _E else 1,
        }


def cases(quick: bool) -> list[Attention | Linear]:
    suite: list[Attention | Linear] = [
        Attention(192, 6000, sliding=True),
        Attention(256, 8192),
        Attention(1024, 6000, sliding=True, segmented=True),
        Attention(1024, 0, segmented=True),
        Attention(512, 2048, segmented=True, nvfp4=True),
        Linear(320, 8704, 6656),
        Linear(512, 19968, 6656, gated=True),
    ]
    if not quick:
        suite.extend(
            [
                Attention(1024, 8192),
                Attention(1024, 8192, segmented=True, nvfp4=True),
                # Exercise the full prefill chunk, not just the dispatch cutovers.
                Attention(4096, 4096, sliding=True),
                Attention(4096, 0),
                Attention(4096, 0, segmented=True, nvfp4=True),
                Linear(4096, 8704, 6656),
                Linear(4096, 6656, 4096),
                Linear(4096, 6656, 19968),
                Linear(4096, 19968, 6656, gated=True),
                Linear(64, 8704, 6656),
                Linear(127, 6656, 4096),
                Linear(1024, 6656, 19968),
                Linear(128, 202048, 6656),
                Linear(1024, 19968, 6656, gated=True),
                Linear(256, 6656, 4096, group_size=128, static=True),
                Linear(256, 19968, 6656, gated=True, static=True),
            ]
        )
    return suite
