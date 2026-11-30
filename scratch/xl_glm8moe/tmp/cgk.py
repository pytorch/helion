"""CPU codegen of the jK pair at world 8, T=6: out (top-k in out) and MoE (picks as inputs)."""
import logging, sys, torch
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as moe, glm5_3_attn_out_tp4 as out
logging.basicConfig(level=logging.ERROR)
i32 = torch.int32
with cg8.ranks(8) as g:
    a = cg8.args_for("glm5_3_attn_out_tp4", 8, g.group_name, 6)
    # (..., part, hilo, sym, 0, gname) -> insert bias, scale, ids, weights, bitmap before rank
    a = (*a[:-2], torch.empty(256), 2.5, torch.empty(8, 8, dtype=i32), torch.empty(8, 8), torch.empty(8, 8, dtype=i32), *a[-2:])
    b = out.glm5_3_attn_out_tp4.bind(a)
    code = b.to_triton_code(out.mk_config(b))
    open("/tmp/eche/oK_cg.py", "w").write(code)
    print("out gen ok", len(code.splitlines()))
    m = cg8.args_for("glm5_3_moe_tp4", 8, g.group_name, 6)
    m = (m[0], torch.empty(8, 8, dtype=i32), torch.empty(8, 8), torch.empty(8, 8, dtype=i32), *m[3:])
    b = moe.glm5_3_moe_tp4.bind(m)
    code = b.to_triton_code(moe.mk_config(b))
    open("/tmp/eche/mK_cg.py", "w").write(code)
    print("moe gen ok", len(code.splitlines()), [ (e.producer_root, e.consumer_root) for e in b.host_function.device_ir.tile_dependency_graph.edges][:6])
