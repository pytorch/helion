import logging, sys, inspect
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as mod
logging.basicConfig(level=logging.ERROR)
with cg8.ranks(8) as g:
    args = cg8.args_for("glm5_3_moe_tp4", 8, g.group_name, 6)
    if "router_logits" in inspect.signature(mod.glm5_3_moe_tp4.fn).parameters:
        args = (args[0], args[1], *args[3:])
    bound = mod.glm5_3_moe_tp4.bind(args)
    gr = bound.host_function.device_ir.tile_dependency_graph
    for e in gr.edges:
        print(e.producer_root, "->", e.consumer_root, sorted(e.tensor_names))
