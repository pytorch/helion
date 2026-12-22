"""CPU codegen coverage for Metal templates that share an Inductor module."""

from __future__ import annotations

import ast
import re

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion import exc
from helion._compiler import host_tensor_placeholders
from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
from helion._compiler._inductor.template_buffer import Placeholder
from helion._compiler.metal.export import record_launches
from helion._compiler.metal.metal_launcher import default_metal_launcher
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _normalized_mm(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    m, k = p.shape
    _, n = v.shape
    out = torch.empty((m, n), dtype=torch.float32, device=p.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        rows = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            pt = p[tm, tk]
            rows = rows + pt.to(torch.float32).sum(-1)
            acc = torch.addmm(acc, pt, v[tk, :])
        out[tm, :] = acc / rows[:, None]
    return out


def test_namespaced_mpp_epilogues_keep_their_own_metadata() -> None:
    # Use the same shader-local scratch names in two templates. Keeping one
    # template's pragma must not leak it into the other shader.
    args = (
        torch.empty((64, 256), dtype=torch.bfloat16),
        torch.empty((256, 64), dtype=torch.bfloat16),
    )
    config = helion.Config(block_sizes=[16, 64], num_warps=2, metal_matmul="mpp")
    sources = []
    for idx, contract in enumerate((False, True)):
        kernel = helion.kernel(
            _normalized_mm, backend="metal", static_shapes=True, fp_contraction=contract
        )
        bound = kernel.bind(args)
        root = ast.parse(bound.to_code(config))
        template = HelionTemplateBuffer.__new__(HelionTemplateBuffer)
        template._helion_kernel = kernel
        template._bound_kernel = bound
        template._rename_with_placeholders(root)
        if idx:
            root.body = [
                s
                for s in root.body
                if not isinstance(s, ast.ImportFrom) or s.module != "__future__"
            ]
        sources.append(
            ast.unparse(root).replace(
                str(Placeholder.KERNEL_NAME), f"generated_kernel_{idx}"
            )
        )
    module = PyCodeCache.load("\n\n".join(sources))
    for idx, contract in enumerate((False, True)):
        entry = getattr(module, f"generated_kernel_{idx}")
        (launch,) = record_launches(entry, args)
        msl = launch.source
        assert ("#pragma clang fp contract(off)" in msl) == (not contract)
        epilogue = msl.rsplit(".run(", 1)[1]
        write = re.search(r"\{ (_mpp_vec\w*)\[[^\n]+ = [^\n]+; \}", epilogue)
        assert write is not None, epilogue
        assert len(re.findall(rf"threadgroup \w+ {write[1]}\[", msl)) == 1
        after_write = epilogue[write.end() :]
        first_read = after_write.index(f"= {write[1]}[")
        assert (
            "threadgroup_barrier(mem_flags::mem_threadgroup);"
            in after_write[:first_read]
        )


def test_scoped_metadata_preserves_late_launcher_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placeholder = "_unloaded_host_tensor_y"
    record = host_tensor_placeholders.record_statement({placeholder: ("y", "store")})
    module = PyCodeCache.load(
        "from helion._compiler.metal.metal_jit import metal_jit\n"
        "@metal_jit(metadata={})\n"
        "def device_kernel():\n"
        "    pass\n" + ast.unparse(record)
    )

    def compile_failure(*args: object) -> None:
        raise SyntaxError(f"use of undeclared identifier '{placeholder}'")

    monkeypatch.setattr(module.device_kernel, "launch", compile_failure)
    with pytest.raises(exc.HostTensorDirectUsage, match="host tensor 'y'"):
        default_metal_launcher(module.device_kernel, (1,))


def test_scoped_metadata_remaps_alias_checks_to_renamed_device_function() -> None:
    from types import SimpleNamespace

    from helion._compiler.metal.backend import MetalBackend
    from helion._compiler.metal.lane_reduction import ALIAS_CHECKS_PREFIX
    from helion._compiler.metal.mpp_matmul import MATERIALIZED_DOTS_PREFIX

    checks = (("out", "x", True),)
    root = ast.parse(
        "from helion._compiler.metal.metal_jit import metal_jit\n"
        f"{ALIAS_CHECKS_PREFIX}_helion_k = {checks!r}\n"
        f"{MATERIALIZED_DOTS_PREFIX}_helion_k = True\n"
        "@metal_jit\n"
        "def _helion_k(x, out):\n"
        "    pass\n"
        "def k(x, out):\n"
        "    return _helion_k\n"
    )
    template = HelionTemplateBuffer.__new__(HelionTemplateBuffer)
    template._helion_kernel = SimpleNamespace(name="k")  # type: ignore[assignment]
    template._bound_kernel = SimpleNamespace(  # type: ignore[assignment]
        env=SimpleNamespace(backend=MetalBackend())
    )
    template._rename_with_placeholders(root)
    source = ast.unparse(root).replace(str(Placeholder.KERNEL_NAME), "gen_0")
    module = PyCodeCache.load(source)
    assert module._helion_k_gen_0._lane_alias_checks == checks
    assert (
        module._helion_k_gen_0._metadata[f"{MATERIALIZED_DOTS_PREFIX}_helion_k_gen_0"]
        is True
    )
