"""CPU codegen of the GLM MoE at world W: PYTHONPATH=<tree> python cgmoe.py W T [DUMP]"""
import logging, sys
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8  # noqa: E402
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as mod  # noqa: E402
logging.basicConfig(level=logging.WARNING)
logging.getLogger("helion._compiler.triton.gluon_ring").setLevel(logging.INFO)
W, T = int(sys.argv[1]), int(sys.argv[2])
with cg8.ranks(W) as g:
    args = cg8.args_for("glm5_3_moe_tp4", W, g.group_name, T)
    import inspect
    if "router_logits" in inspect.signature(mod.glm5_3_moe_tp4.fn).parameters:
        args = (args[0], args[1], *args[3:])  # logits replace the router weight (moe_cmp8's FOLD call)
    bound = mod.glm5_3_moe_tp4.bind(args)
    graph = bound.host_function.device_ir.tile_dependency_graph
    cfg = mod.mk_config(bound)
    print("dsmem", [(ld.tensor_name, ld.root, f) for (_, ld), f in zip(graph.dsmem_candidates, cfg.config["cross_loop_dsmem"]) if f])
    code = bound.to_triton_code(cfg)
    print("gen ok", len(code.splitlines()), "cluster_send", code.count("cluster_send("), "recv", code.count("cluster_recv("), "cluster", "_cluster_size=6" in code)
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(code)
