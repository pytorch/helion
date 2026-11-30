"""CPU bind + codegen of glm5_3_moe_front_tp4 at world 8 (cg8's fake group): PYTHONPATH=<tree> python cgfuse.py [DUMP]"""
import os, re, sys, time, traceback
os.environ["QREP"] = "1"
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8  # noqa: E402
import torch  # noqa: E402
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_front_tp4 as mod  # noqa: E402

T = int(os.environ.get("T", "6"))
with cg8.ranks(8) as g:
    moe = cg8.args_for("glm5_3_moe_tp4", 8, g.group_name, T)[:-1]
    fr = cg8.args_for("glm5_3_attn_front_tp4", 8, g.group_name, T)[1:-2]
    args = (*moe, *fr, g.group_name)
    t0 = time.time()
    bound = mod.glm5_3_moe_front_tp4.bind(args)
    spec = bound.config_spec
    print("block_sizes", len(spec.default_config().config["block_sizes"]), "ws groups", len(spec.range_warp_specialize),
          "tails", len(spec.cross_loop_tmem_prefetch), flush=True)
    config = mod.mk_config(bound)
    code = bound.to_triton_code(config)
    ring = sorted(set(re.findall(r"ring_descriptor\((\w+),", code)))
    print(f"gen ok {time.time() - t0:.0f}s {len(code.splitlines())} lines ring {ring}", flush=True)
    print("fills", code.count("ring_fill("), "passes", code.count("ring_pass("), "tail_fill", code.count("tail_fill("))
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(code)
