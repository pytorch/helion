"""[glm8 TP8 copy of microbench/glm53attn/moe_cmp.py: any world (2 trays: torchrun --nnodes 2), per-rank MoE shape
from the world (intermediate 2048 / W), ours compiled with the config its binding derives (compile_kernel)]
Stock SGLang GLM-5.3 TP4 MoE chain (the served flashinfer_trtllm path, production command defaults) vs our
Helion MoE megakernel on IDENTICAL inputs: same per-rank synthetic expert weights (_setup.benchmark_weights: already
in FlashInfer's trtllm-gen layout), same served verify windows (router input x, the layer's router and bias).

Stock chain, as DeepseekV2MoE.forward_normal_dual_stream issues it under the decode CUDA graph (SGLang main):
  main: router tiny_gemm_bf16 (fp32 logits) -> flashinfer fp4_quantize (cute-dsl, linear scales) ->
        trtllm_fp4_block_scale_moe (DeepSeekV3 routing in-kernel: n_group 1, topk_group 1, routed scale 2.5,
        do_finalize=False: deferred finalize, enable_pdl, tune bucket next_pow2(T))
  alt : shared expert: mm_bf16 cute-dsl (gate_up) -> jit silu_and_mul -> mm_bf16 cute-dsl (down)
  main: wait alt -> moe_finalize_fuse_shared (routed sum + shared add, PDL) ->
        flashinfer allreduce_fusion kARResidualRMSNorm (mnnvl workspace, max_token_num 2048, PDL)
FlashInfer tactics: the served autotune cache (rank_tp{r}_pp0_dp0.json) is loaded; misses are reported.

Per point (WINDOWS file, T): correctness of the two on layer 0 (ids, residual_out, normed output), then
cold-weight CUDA-graph timing (LAYERS distinct layer copies back to back x REPS, graph_time) of stock and ours,
and a per-kernel breakdown of one stock replay (rank 0).
  torchrun --nproc-per-node=4 stock_moe.py T:WINDOWS_FILE ...      env: LAYERS (8), REPS (4), PROF (1), CACHE, TUNE"""
import os
import sys

import torch
import torch.distributed as dist

from pretuned_kernels.megakernels._distributed import initialize, initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES, WORLD_SIZE, graph_time, symmetric_partials
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS

_, _, group = initialize_group("moe_cmp8")
rank, world = group.rank(), group.size()


def say(s):
    if rank == 0:
        print(s, flush=True)


dev = torch.device("cuda", torch.cuda.current_device())
LAYERS = int(os.environ.get("LAYERS", "8"))
REPS = int(os.environ.get("REPS", "4"))
PROF = int(os.environ.get("PROF", "1"))
CACHE = os.environ.get(
    "CACHE",
    # the served TP8 stock server's own startup autotune (job 2911531): 8 ranks, trtllm fp4 MoE at intermediate 256
    "/checkpoint/pytorch/eche/glm/cache/sglang_main/flashinfer/autotune/0.7.4/sm103/1e2d35fe19f27870")
TUNE = int(os.environ.get("TUNE", "0"))  # 1: then autotune the stock chain at exactly T and time it again
import dataclasses  # noqa: E402
import helion  # noqa: E402
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as moe_mod  # noqa: E402
SH = dataclasses.replace(_setup.MoeShape(), intermediate=2048 // world, shared_intermediate=2048 // world)


def glm5_3_moe_tp4(*args):
    return moe_mod.compile_kernel(args)(*args)  # config derived at bind (mk_config)


H, N, E, K = SH.hidden, SH.intermediate, SH.num_experts, SH.top_k


# ---- stock library ops ------------------------------------------------------------------------------------------
import flashinfer  # noqa: E402
import flashinfer.comm as fic  # noqa: E402
from flashinfer.autotuner import AutoTuner  # noqa: E402
from flashinfer.comm.mnnvl import TorchDistBackend  # noqa: E402
from flashinfer.fused_moe import trtllm_fp4_block_scale_moe  # noqa: E402
from flashinfer.gemm import mm_bf16  # noqa: E402
from sglang.kernels.ops.activation.activation import silu_and_mul  # noqa: E402
from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16  # noqa: E402
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared  # noqa: E402

assert can_use_tiny_gemm(E, H)
tuner = AutoTuner.get()
cache_file = os.path.join(CACHE, f"rank_tp{rank}_pp0_dp0.json")
# The TP4 served cache has ranks 0-3 only (and TP4 shapes): a rank without its file runs the default tactics,
# reported as misses below.
loaded = tuner.load_configs(cache_file) if os.path.exists(cache_file) else "no file"
say(f"autotune cache {cache_file}: loaded={loaded}")

cpu_group = dist.new_group(backend="gloo")


class _FixedTorchDistBackend(TorchDistBackend):
    """SGLang's flashinfer_comm_fusion wrapper: NCCL group for device mapping, gloo for broadcasts."""

    def __init__(self, device_group, cpu_group):
        super().__init__(group=device_group)
        self._cpu_group = cpu_group

    def bcast(self, data, root):
        ranks = dist.get_process_group_ranks(self._cpu_group)
        obj = [data]
        dist.broadcast_object_list(obj, src=ranks[root], group=self._cpu_group)
        return obj[0]


workspace = None
if world > 1:
    workspace = fic.create_allreduce_fusion_workspace(
        backend="mnnvl", world_size=world, rank=rank, max_token_num=2048, hidden_dim=H, dtype=torch.bfloat16,
        gpus_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", world)), comm_backend=_FixedTorchDistBackend(group, cpu_group), group=group)
    say(f"allreduce fusion workspace backend={workspace.backend}")
else:
    say("world 1 (debug): the all-reduce fusion is replaced by a torch add + RMSNorm")
alt = torch.cuda.Stream()


def next_pow2(n):
    return 1 << (n - 1).bit_length()


import inspect as _inspect
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as _MOE_MOD
# [glm8] router-fold trees: the MoE MK takes the FP32 router logits (here x @ router^T in torch, stock's GEMM)
FOLD = "router_logits" in _inspect.signature(_MOE_MOD.glm5_3_moe_tp4.fn).parameters
IDS = 3 if FOLD else 4  # topk_ids' output index
# [xl] top-k-in-out trees: the MoE MK takes the picks (ids, weights, bitmap; rows past T: none), here from the
# logits by the same rule (stable sort of sigmoid + bias: ties to the lower expert)
KTOP = "token_experts" in _inspect.signature(_MOE_MOD.glm5_3_moe_tp4.fn).parameters


def ktop_args(logits, bias):
    T = logits.shape[0]
    scores = torch.sigmoid(logits)
    ids = torch.sort(scores + bias, dim=-1, descending=True, stable=True)[1][:, :K]
    w = scores.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * SH.routed_scale
    tid = torch.full((8, K), E, dtype=torch.int32, device=dev)
    tw = torch.zeros((8, K), dtype=torch.float32, device=dev)
    bm = torch.zeros((8, E // 32), dtype=torch.int64, device=dev)
    tid[:T], tw[:T] = ids.int(), w
    bm[:T].scatter_add_(1, ids // 32, (1 << (ids % 32)).long())
    bm = torch.where(bm >= 2 ** 31, bm - 2 ** 32, bm).int()
    return tid, tw, bm


class Layer:
    """One layer copy: this rank's weights (shared by both implementations) and the window inputs."""

    def __init__(self, i):
        w = _setup.moe_benchmark_weights(i, rank, dev, SH)
        self.w = w
        self.args = list(_setup.moe_weight_args(w, SH))
        self.g1_scale_c = (w["alpha1"] * w["act_global"]).float().contiguous()

    def set_window(self, win, T):
        self.x = win["x"][:T].to(dev, torch.bfloat16).contiguous()
        self.router = win["router"].to(dev, torch.bfloat16).contiguous()
        self.bias = win["bias"].to(dev, torch.float32).contiguous()
        if KTOP:
            self.logits = (self.x.float() @ self.router.float().T).contiguous()
            self.ids, self.weights, self.bitmap = ktop_args(self.logits, self.bias)
            self.args = [self.ids, self.weights, self.bitmap, *list(_setup.moe_weight_args(self.w, SH))[2:]]
        elif FOLD:
            self.logits = (self.x.float() @ self.router.float().T).contiguous()
            # [xl] the logits replace the router weight (be401911d's signature)
            self.args = [self.logits, self.bias, *list(_setup.moe_weight_args(self.w, SH))[2:]]
        else:
            self.args[0], self.args[1] = self.router, self.bias


def stock_layer(L, residual, norm_weight, replay_ids=None):
    w, T = L.w, L.x.shape[0]
    main = torch.cuda.current_stream()
    alt.wait_stream(main)
    logits = tiny_gemm_bf16(L.x, L.router, out_dtype=torch.float32)
    hs_fp4, hs_sf = flashinfer.fp4_quantize(L.x, w["input_global"], 16, False, False, backend="cute-dsl")
    hs_fp4 = hs_fp4.reshape(T, H // 2)
    hs_sf = hs_sf.view(torch.float8_e4m3fn).reshape(T, H // 16)
    kw = {} if replay_ids is None else {"routing_replay_out": replay_ids}
    res = trtllm_fp4_block_scale_moe(
        routing_logits=logits, routing_bias=L.bias, hidden_states=hs_fp4, hidden_states_scale=hs_sf,
        gemm1_weights=w["w13"], gemm1_weights_scale=w["w13s"].view(torch.float8_e4m3fn), gemm1_bias=None,
        gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None,
        gemm2_weights=w["w2"], gemm2_weights_scale=w["w2s"].view(torch.float8_e4m3fn), gemm2_bias=None,
        output1_scale_scalar=L.g1_scale_c, output1_scale_gate_scalar=w["alpha1"],
        output2_scale_scalar=w["alpha2"], per_token_scale=None,
        num_experts=E, top_k=K, n_group=1, topk_group=1, intermediate_size=N,
        local_expert_offset=0, local_num_experts=E, routed_scaling_factor=SH.routed_scale,
        routing_method_type=2,  # DeepSeekV3 (GLM config has no routing_method_type)
        do_finalize=False, activation_type=3, tune_max_num_tokens=next_pow2(T), enable_pdl=True,
        output=torch.empty(T, H, dtype=torch.bfloat16, device=dev), **kw)
    gemm2_out, expert_weights, perm = res[:3]
    with torch.cuda.stream(alt):
        gate_up = mm_bf16(L.x, w["sw13"].T, None, pdl=True, backend="cute-dsl")
        act = silu_and_mul(gate_up)
        shared = mm_bf16(act, w["sw2"].T, None, pdl=True, backend="cute-dsl")
    main.wait_stream(alt)
    fin = moe_finalize_fuse_shared(gemm2_out, perm, expert_weights, shared, K, enable_pdl=True)
    if workspace is None:
        r = fin.float() + residual.float()
        res_out = r.to(torch.bfloat16)
        rf = res_out.float()
        norm_out = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + NORM_EPS) * norm_weight.float()).to(
            torch.bfloat16)
        return norm_out, res_out, fin
    norm_out = torch.empty_like(fin)
    res_out = torch.empty_like(residual)
    fic.allreduce_fusion(
        input=fin, workspace=workspace, pattern=fic.AllReduceFusionPattern.kARResidualRMSNorm,
        launch_with_pdl=True, trigger_completion_at_end=False, residual_out=res_out, norm_out=norm_out,
        residual_in=residual, rms_gamma=norm_weight, rms_eps=NORM_EPS, use_oneshot=None)
    return norm_out, res_out, fin


def rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


def kernel_table(step, calls):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    from contextlib import nullcontext
    from torch.profiler import ProfilerActivity, profile
    with (profile(activities=[ProfilerActivity.CUDA]) if rank == 0 else nullcontext()) as prof:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    dist.barrier()
    if rank != 0:
        return
    evs = [e for e in prof.events() if e.device_type.name == "CUDA"]
    stats = {}
    for e in evs:
        d = stats.setdefault(e.name[:90], [0, 0.0])
        d[0] += 1
        d[1] += e.time_range.end - e.time_range.start
    n = 3 * calls
    for name, (cnt, dur) in sorted(stats.items(), key=lambda kv: -kv[1][1]):
        print(f"    {dur / n:7.2f} us/layer  {cnt / n:4.1f}x  {name}", flush=True)
    t0 = min(e.time_range.start for e in evs)
    t1 = max(e.time_range.end for e in evs)
    print(f"    span {(t1 - t0) / n:7.2f} us/layer (3 replays)", flush=True)


layers = [Layer(i) for i in range(LAYERS)]
torch.cuda.empty_cache()
g = torch.Generator(device=dev)
g.manual_seed(3)
partials = None
for point in sys.argv[1:]:
    T, path = point.split(":", 1)
    T = int(T)
    wins = torch.load(path)
    for i, L in enumerate(layers):
        L.set_window(wins[i % len(wins)], T)
    residual = torch.randn(T, H, generator=g, device=dev).to(torch.bfloat16)
    norm_weight = (1 + 0.1 * torch.randn(H, generator=g, device=dev)).to(torch.bfloat16)
    partials = symmetric_partials(T, H, group.group_name, dev)
    tag = f"T={T} {os.path.basename(path)}"

    # correctness on every layer copy (the windows differ per layer)
    worst = [0.0, 0.0, 0.0]
    ids_ok = 0
    miss0 = tuner.stats.cache_misses
    for L in layers:  # the timed call (no routing replay): its tactic lookups
        stock_layer(L, residual, norm_weight)
    torch.cuda.synchronize()
    misses = tuner.stats.cache_misses - miss0
    for i, L in enumerate(layers):
        replay = torch.zeros(T, K, dtype=torch.int16, device=dev)
        s_norm, s_res, s_fin = stock_layer(L, residual, norm_weight, replay_ids=replay)
        out = glm5_3_moe_tp4(L.x, *L.args, residual, norm_weight, partials[i % 2], group.group_name)
        torch.cuda.synchronize()
        ours_ids = (L.ids if KTOP else out[IDS])[:T, :K].long()
        same = torch.equal(ours_ids.sort(-1).values, replay.long().sort(-1).values)
        ids_ok += int(same)
        worst[0] = max(worst[0], rel_rms(out[1], s_res))
        worst[1] = max(worst[1], rel_rms(out[0], s_norm))
        distinct = len(set(ours_ids.flatten().tolist()))
        if i == 0:
            say(f"[{tag}] layer0 distinct={distinct} ids_equal={same} "
                f"residual_out rel-rms {rel_rms(out[1], s_res):.2e} output rel-rms {rel_rms(out[0], s_norm):.2e}")
    say(f"[{tag}] check: ids equal on {ids_ok}/{LAYERS} layers; worst rel-rms residual_out {worst[0]:.2e} "
        f"output {worst[1]:.2e}; autotune cache misses {misses} "
        f"{dict((k, len(v)) for k, v in tuner.stats.cache_miss_config_collection.items()) if misses else ''}")

    def step_stock():
        for L in layers:
            stock_layer(L, residual, norm_weight)

    def step_ours():
        for i, L in enumerate(layers):
            glm5_3_moe_tp4(L.x, *L.args, residual, norm_weight, partials[i % 2], group.group_name)

    for rnd in range(2):
        sm, smin = graph_time(step_stock, LAYERS, REPS)
        om, omin = graph_time(step_ours, LAYERS, REPS)
        say(f"[{tag}] r{rnd + 1} stock chain us/layer med {sm:.2f} min {smin:.2f} | "
            f"ours med {om:.2f} min {omin:.2f} | ours/stock {om / sm:.3f}")
    if TUNE:
        from flashinfer.autotuner import autotune
        with autotune(True, tuning_buckets=(T,)):
            for L in layers[:1]:
                stock_layer(L, residual, norm_weight)
        torch.cuda.synchronize()
        dist.barrier()
        for rnd in range(2):
            sm, smin = graph_time(step_stock, LAYERS, REPS)
            om, omin = graph_time(step_ours, LAYERS, REPS)
            say(f"[{tag}] tuned-T r{rnd + 1} stock chain (FlashInfer autotuned at T={T}) us/layer med {sm:.2f} "
                f"min {smin:.2f} | ours med {om:.2f} min {omin:.2f} | ours/stock {om / sm:.3f}")
    if PROF:
        say(f"[{tag}] stock per-kernel (one graph of {LAYERS} layers):")
        kernel_table(step_stock, LAYERS)
        say(f"[{tag}] ours per-kernel:")
        kernel_table(step_ours, LAYERS)
dist.barrier()
dist.destroy_process_group()
