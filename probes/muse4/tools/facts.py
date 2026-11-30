import os, sys, json
tree = sys.argv[1]
sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p, "pretuned_kernels"))]
sys.path.insert(0, tree); sys.path.insert(1, "/home/eche/local/fin/cgcheck")
import builders
ctx = builders.Ctx(tree)
for label, kernel, args, config in builders.REGISTRY["muse_spark_layer_tp4"](ctx):
    if "swa" not in label: continue
    b = kernel.bind(args)
    facts = [(f.indexing_index, f.kind, f.tensor_name) for f in b.config_spec.memory_op_facts]
    json.dump(facts, open(sys.argv[2], "w"))
    print(label, len(facts)); break
