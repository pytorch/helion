"""CPU codegen of the front at world W (QREP=1: replicated): PYTHONPATH=<tree> QREP=1 python cgfront.py W T [DUMP]"""
import logging, os, re, sys
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8  # noqa: E402
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_attn_front_tp4 as mod  # noqa: E402
logging.basicConfig(level=logging.WARNING)
for n in ("helion._compiler.cross_loop_dsmem", "helion._compiler.triton.gluon_ring"):
    logging.getLogger(n).setLevel(logging.INFO)
W, T = int(sys.argv[1]), int(sys.argv[2])
with cg8.ranks(1 if os.environ.get("QREP") == "1" else W) as g:  # rep: a 1-rank q_a group
    bound = mod.glm5_3_attn_front_tp4.bind(cg8.args_for("glm5_3_attn_front_tp4", W, g.group_name, T))
    graph = bound.host_function.device_ir.tile_dependency_graph
    print("dsmem candidates", [(ld.tensor_name, ld.root) for _, ld in graph.dsmem_candidates])
    cfg = mod.mk_config(bound)
    print("dsmem flags", cfg.config.get("cross_loop_dsmem"))
    code = bound.to_triton_code(cfg)
    print("gen ok", len(code.splitlines()), "cluster_send", code.count("cluster_send"), "cluster_ready", code.count("cluster_ready("))
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(code)
