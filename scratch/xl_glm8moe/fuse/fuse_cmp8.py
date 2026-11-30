"""TP8 MoE + next-layer front: the served pair (glm5_3_moe_tp4 then glm5_3_attn_front_tp4, replicated q_a) vs the fused
glm5_3_moe_front_tp4, same inputs (real served windows for the router). Check: fused outputs vs the pair's (MoE output /
residual, top-k ids, q_lora, FP8 q, cache rows). Timing: graph_time of LAYERS layer copies (cold weights) x REPS, rounds
alternate the order; also the MoE alone and the front alone.
  torchrun --nnodes 2 --nproc-per-node 4 fuse_cmp8.py T:WINDOWS ...      env: LAYERS (8) REPS (4) ROUNDS (3) ARMS"""
import dataclasses
import os
import sys

import torch
import torch.distributed as dist

from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time, symmetric_partials
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_attn_front_tp4 as fm
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_front_tp4 as fu
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as mm

_, _, group = initialize_group("fuse_cmp8")
rank, world = group.rank(), group.size()
self_group = [dist.new_group([r]) for r in range(world)][rank]
dev = torch.device("cuda", torch.cuda.current_device())
LAYERS = int(os.environ.get("LAYERS", "8"))
REPS = int(os.environ.get("REPS", "4"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
ARMS = os.environ.get("ARMS", "pair+fused+moe+front").split("+")
MSH = dataclasses.replace(_setup.MoeShape(), intermediate=2048 // world, shared_intermediate=2048 // world)
ASH = dataclasses.replace(_setup.AttnShape(), heads=64 // world)
H = MSH.hidden


def say(s):
    if rank == 0:
        print(s, flush=True)


def rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


def slowest(x):
    t = torch.tensor([x], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def run(compile_kernel, args):
    return compile_kernel(args)(*args)


class Layer:
    def __init__(self, i, T):
        self.w = _setup.moe_benchmark_weights(i, rank, dev, MSH)
        self.margs = list(_setup.moe_weight_args(self.w, MSH))
        fw, _, cs, positions, kv_cache, cache_loc = fm._inputs(ASH, i, rank, T, dev)
        self.fw, self.cs, self.positions, self.cache_loc = fw, cs, positions, cache_loc
        self.q_a = fw["qkv_a"][: ASH.q_lora].contiguous()
        self.kv_pair, self.kv_fused = kv_cache, kv_cache.clone()

    def set_window(self, win, T):
        self.x = win["x"][:T].to(dev, torch.bfloat16).contiguous()
        self.margs[0] = win["router"].to(dev, torch.bfloat16).contiguous()
        self.margs[1] = win["bias"].to(dev, torch.float32).contiguous()

    def front_args(self, x, kv, partial):
        w = self.fw
        return (x, self.q_a, w["kv_a"], w["q_a_norm"], w["kv_a_norm"], w["q_b"], w["w_uk"], self.cs, self.positions,
                self.cache_loc, kv, partial, self_group.group_name)

    def moe(self, residual, norm_weight, partial):
        return run(mm.compile_kernel, (self.x, *self.margs, residual, norm_weight, partial, group.group_name))

    def pair(self, residual, norm_weight, partial, qpartial):
        out = self.moe(residual, norm_weight, partial)
        return out, run(fm.compile_kernel, self.front_args(out[0], self.kv_pair, qpartial))

    def fused(self, residual, norm_weight, partial):
        w = self.fw
        return run(fu.compile_kernel, (self.x, *self.margs, residual, norm_weight, partial, self.q_a, w["kv_a"],
                                       w["q_a_norm"], w["kv_a_norm"], w["q_b"], w["w_uk"], self.cs, self.positions,
                                       self.cache_loc, self.kv_fused, group.group_name))


g = torch.Generator(device=dev)
g.manual_seed(11)
for point in sys.argv[1:]:
    T, path = point.split(":", 1)
    T = int(T)
    tag = f"T={T} {os.path.basename(path)}"
    wins = torch.load(path)
    layers = [Layer(i, T) for i in range(LAYERS)]
    for i, L in enumerate(layers):
        L.set_window(wins[i % len(wins)], T)
    residual = torch.randn(T, H, generator=g, device=dev).to(torch.bfloat16)
    norm_weight = (1 + 0.1 * torch.randn(H, generator=g, device=dev)).to(torch.bfloat16)
    partials = symmetric_partials(T, H, group.group_name, dev)
    qpartials = symmetric_partials(T, ASH.q_lora, self_group.group_name, dev)
    torch.cuda.empty_cache()
    worst = {}
    for i, L in enumerate(layers):
        (m, (ql, q8)) = L.pair(residual, norm_weight, partials[i % 2], qpartials[i % 2])
        f = L.fused(residual, norm_weight, partials[i % 2])
        torch.cuda.synchronize()
        cmp = {"output": (f[0], m[0]), "residual_out": (f[1], m[1]), "q_lora": (f[5], ql),
               "q8": (f[6].float(), q8.float()),
               "cache rows": (L.kv_fused[L.cache_loc].float(), L.kv_pair[L.cache_loc].float())}
        ids = torch.equal(f[4][:T].sort(-1).values, m[4][:T].sort(-1).values)
        worst["ids"] = worst.get("ids", True) and ids
        for k, (a, b) in cmp.items():
            worst[k] = max(worst.get(k, 0.0), rel_rms(a, b))
            if torch.equal(a, b):
                worst.setdefault(k + " bitwise", 0)
            else:
                worst[k + " bitwise"] = worst.get(k + " bitwise", 0) + 1
    say(f"[{tag}] fused vs pair: ids equal {worst.pop('ids')}; " + ", ".join(
        f"{k} {v:.2e}" if "bitwise" not in k else f"{k} differs on {v}/{LAYERS}" for k, v in worst.items()))

    steps = {
        "pair": lambda: [L.pair(residual, norm_weight, partials[i % 2], qpartials[i % 2]) for i, L in enumerate(layers)],
        "fused": lambda: [L.fused(residual, norm_weight, partials[i % 2]) for i, L in enumerate(layers)],
        "moe": lambda: [L.moe(residual, norm_weight, partials[i % 2]) for i, L in enumerate(layers)],
        "front": lambda: [run(fm.compile_kernel, L.front_args(L.x, L.kv_pair, qpartials[i % 2]))
                          for i, L in enumerate(layers)],
    }
    arms = [(a, steps[a]) for a in ARMS]
    for rnd in range(ROUNDS):
        order = arms if rnd % 2 == 0 else arms[::-1]
        res = {}
        for name, step in order:
            med, mn = graph_time(step, LAYERS, REPS)
            res[name] = (slowest(med), slowest(mn))
        say(f"[{tag}] r{rnd + 1} us/layer (slowest rank) " + " | ".join(
            f"{n} med {res[n][0]:.2f} min {res[n][1]:.2f}" for n, _ in arms))
dist.barrier()
dist.destroy_process_group()
