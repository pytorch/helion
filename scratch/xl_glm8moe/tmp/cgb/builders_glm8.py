"""World-8 (TP8) GLM-5.3 builders for cgalloc.py, from glm8's cg8.py arg builders (read-only import): replicated
q_a front (QREP=1), 152 modelled SMs, the module's mk_config."""
import importlib
import os
import sys

os.environ.setdefault("QREP", "1")
sys.path.insert(0, "/home/eche/local/fin/par/glm8/tools")
import cg8  # noqa: E402

import builders  # noqa: E402

_CASES = {"glm8_moe": ("glm5_3_moe_tp4", 6), "glm8_front": ("glm5_3_attn_front_tp4", 6),
          "glm8_out": ("glm5_3_attn_out_tp4", 6), "glm8_fuse": ("glm5_3_moe_front_tp4", 6)}


class _Prebound:
    def __init__(self, code):
        self.code = code

    def bind(self, args):
        return self

    def to_triton_code(self, config):
        return self.code


def _make(key):
    name, tokens = _CASES[key]

    def build(ctx):
        mod = importlib.import_module(f"pretuned_kernels.megakernels.glm5_3_tp4.{name}")
        kernel = getattr(mod, name)
        with cg8.ranks(1 if os.environ.get("QREP") == "1" else 8, sms=148) as group:
            if name == "glm5_3_moe_front_tp4":
                moe = cg8.args_for("glm5_3_moe_tp4", 8, group.group_name, tokens)[:-1]
                front = cg8.args_for("glm5_3_attn_front_tp4", 8, group.group_name, tokens)[1:-2]
                args = (*moe, *front, group.group_name)
            else:
                args = cg8.args_for(name, 8, group.group_name, tokens)
            bound = kernel.bind(args)
            config = mod.mk_config(bound) if hasattr(mod, "mk_config") else kernel.configs[0]
            code = bound.to_triton_code(config)
        yield f"t{tokens}", _Prebound(code), None, config

    builders.builder(key)(build)


for _k in _CASES:
    _make(_k)
