"""The ptxas options of a tcgen05 kernel whose CTAs take tile after tile, and
the loop of its TMA warp in the SASS."""

from __future__ import annotations

import ast
import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cute_offline
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion._testing.cute_epilogue import gb300_render_target
import helion.language as hl
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def matmul(a: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
    for m, n in hl.tile(y.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[m, k], w[k, n])
        y[m, n] = acc.to(torch.bfloat16)


@functools.cache
def _render(
    pid_type: str, ptxas_opt_level: int | None = None, l2_grouping: int = 1
) -> str:
    kernel = helion.kernel(
        matmul,
        backend="cute",
        static_shapes=True,
        cute_ptxas_opt_level=ptxas_opt_level,
    )
    config = {
        "block_sizes": [128, 64, 64],
        "pid_type": pid_type,
        "l2_groupings": [l2_grouping],
    } | (
        {"tcgen05_ab_stages": 4}
        if pid_type == "flat"
        else {
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_ab_stages": 16,
        }
    )
    # (The default splits K over clusters of CTAs. With a pair of CTAs in its place the
    # split would go through a workspace on the GPU.)
    with gb300_render_target(), without_product_tile_default():
        bound = kernel._bind_isolated(_operands())
        values = bound.config_spec.default_config().config | config
        bound.config_spec.normalize(values, _fix_invalid=True)
        assert {key: values[key] for key in config} == config
        return bound.to_code(helion.Config.from_dict(values))


def _operands() -> tuple[torch.Tensor, ...]:
    bf16 = torch.bfloat16
    a, w = torch.empty(256, 4096, dtype=bf16), torch.empty(256, 4096, dtype=bf16)
    return a, w.t(), torch.empty(256, 256, dtype=bf16)


def _options(code: str) -> list[str]:
    return [
        ast.literal_eval(keyword.value)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "cute_compile_options"
    ]


def test_a_persistent_kernel_asks_ptxas_for_level_6() -> None:
    #     _launcher(_helion_matmul, (2, 1, ...), a, w, y, block=(32, 6, 1),
    #         cute_compile_options="--ptxas-options='--register-usage-level=6'")
    level = "--register-usage-level=6"
    assert _options(_render("persistent_blocked")) == [f"--ptxas-options='{level}'"]
    # l2_groupings only changes the order in which the CTAs take the tiles.
    grouped = _render("persistent_blocked", l2_grouping=4)
    assert _options(grouped) == [f"--ptxas-options='{level}'"]
    # ptxas reads one --ptxas-options.
    assert _options(_render("persistent_blocked", ptxas_opt_level=2)) == [
        f"--ptxas-options='-O2 {level}'"
    ]
    # A CTA of a flat kernel runs one tile. Its launch names no option.
    assert _options(_render("flat")) == []


def _tma_loop(sass: str) -> list[str]:
    """The instructions of the innermost loop that issues the operand loads."""
    lines = re.findall(
        r"^\s*(?:/\*[0-9a-f]+\*/\s+(.*?);|(\.L\w+):)", sass, re.MULTILINE
    )
    labels = {label: i for i, (_, label) in enumerate(lines) if label}
    loops = []
    for i, (text, _) in enumerate(lines):
        target = re.search(r"\bBRA\b.*`\((\.L\w+)\)", text)
        if target and labels[target[1]] <= i:
            body = [text for text, _ in lines[labels[target[1]] : i + 1] if text]
            if any("UTMALDG" in text for text in body):
                loops.append(body)
    return min(loops, key=len)


@pytest.mark.slow
def test_the_tma_loop_computes_only_what_depends_on_the_k_block(
    tmp_path: Path,
) -> None:
    if sass_check.cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    code = _render("persistent_blocked")

    def loop(level: int) -> list[str]:
        source = tmp_path / f"level_{level}.py"
        source.write_text(code.replace("level=6", f"level={level}"))
        (cubin,) = cute_offline.offline_cubins(
            source,
            "matmul",
            _operands(),
            target=gb300_render_target,
            arch="sm_103a",
            num_sm=152,
        )
        return _tma_loop(sass_check.disassemble(cubin))

    hoisted, default = loop(6), loop(5)
    loads = [sum("UTMALDG" in text for text in body) for body in (hoisted, default)]
    assert loads[0] == loads[1] > 0
    # S2UR UR8, SR_CgaCtaId and S2UR UR11, SR_SWINHI: what each load of the
    # default level reads again.
    reads = [sum("S2UR" in text for text in body) for body in (hoisted, default)]
    assert reads[0] == 0
    assert reads[1] >= loads[1]
    assert len(hoisted) < len(default)
