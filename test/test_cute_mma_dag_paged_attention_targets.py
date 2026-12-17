"""``examples/paged_attention.py`` on GPUs without tensor memory.

CI runs the CuTe backend on B200s, and its CPU lane models a B200
(``test_cute_mma_dag_paged_attention``).  On an H100 (sm_90) or an A100
(sm_80) the MMA dataflow owner still lowers the example, in its warp mode
(``mma.sync``): the tensor-memory mode is admitted at capability major 10
only (``cute_mma_dag_tcgen05.tcgen05_facts``), and the backend has no wgmma
mode.  These tests bind the example against the ``target_facts`` models of
those devices with a warp-only MMA support record; the slow tier compiles
the warp kernels for sm_90a and sm_80 through the CuTe DSL without a GPU.
Nothing here runs a kernel on such a device.
"""

from __future__ import annotations

import contextlib
import functools
import re
from typing import TYPE_CHECKING

import pytest

import helion
from helion._compiler.cute.autotune.heuristics.cute_mma_dag import CuteMmaDagHeuristic
from helion._compiler.cute.target_facts import A100
from helion._compiler.cute.target_facts import H100
from helion._testing import EXAMPLES_DIR
from helion._testing import cpu_render_target
from helion._testing import import_path
from helion._testing.cute_codegen import compile_only_launcher
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import offline_dsl_arch
from helion._testing.cute_codegen import warp_only_mma_support
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import paged_batch

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    import types

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# Each device model and the CuTe DSL target a kernel launched on it compiles
# for (the launcher's ``_ensure_cute_dsl_arch_env``).
_TARGETS = {"h100": (H100, "sm_90a"), "a100": (A100, "sm_80")}
# The example's prefill / mixed config (32 tokens, four 16-key pages a tile)
# and its decode config (one token) in ``DEFAULT_CONFIGS``.
_PREFILL = 0
_DECODE = 2


@functools.cache
def _example() -> types.ModuleType:
    return import_path(EXAMPLES_DIR / "paged_attention.py")


@functools.cache
def _arguments() -> tuple[object, ...]:
    # 32 query heads over 8 KV heads, 128-wide heads: a mixed batch of a
    # decode, a short prefill and a longer one.
    batch = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=32, num_kv_heads=8, head_dim=128
    )
    return kernel_arguments(_example(), batch)


@contextlib.contextmanager
def _target(name: str, *, compile_for: bool = False) -> Iterator[None]:
    """CPU source generation for the model ``name``; ``compile_for`` also
    permits offline compilation for its DSL target."""
    model, arch = _TARGETS[name]
    with cpu_render_target(
        model, mma_support=warp_only_mma_support(), forbid_native=not compile_for
    ):
        if compile_for:
            with offline_dsl_arch(arch):
                yield
        else:
            yield


@functools.cache
def _bound(name: str) -> BoundKernel[object]:
    model, _ = _TARGETS[name]
    with _target(name):
        return cpu_bind(
            _example().paged_attention_kernel,
            _arguments(),
            capability=model.capability,
            num_sm=model.num_sm,
        )


@functools.cache
def _source(name: str, index: int, *, pdl: bool = False) -> str:
    config = _example().DEFAULT_CONFIGS[index]
    if pdl:
        config = helion.Config(**config.config, cute_pdl=True)
    with _target(name):
        return _bound(name).to_code(config)


@pytest.mark.parametrize("name", list(_TARGETS))
def test_every_config_takes_the_warp_mode(name: str) -> None:
    bound = _bound(name)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    # The owner matches the example as it does on a B200, without the
    # tensor-memory facts: the device has no tcgen05.
    assert facts is not None and facts.owner_only
    assert facts.tcgen05 is None
    assert spec.cute_mma_dag is not None
    choices = spec.cute_mma_dag.choices
    assert "warp" in choices and "tcgen05" not in choices
    with _target(name), bound.env:
        # The example's configs name tiles only (written for another
        # backend); each takes the warp mode, as do the default and every
        # seed of a search.
        modes = [
            dict(spec.normalized_config(config))["cute_mma_dag"]
            for config in _example().DEFAULT_CONFIGS
        ]
        default = dict(spec.default_config())["cute_mma_dag"]
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert modes == ["warp"] * len(_example().DEFAULT_CONFIGS)
    assert default == "warp"
    assert seeds and {seed.config["cute_mma_dag"] for seed in seeds} == {"warp"}


@pytest.mark.parametrize("name", list(_TARGETS))
def test_warp_source_fits_the_device(name: str) -> None:
    model, _ = _TARGETS[name]
    prefill = _source(name, _PREFILL)
    # The decode config asks for programmatic dependent launch as well.
    decode = _source(name, _DECODE, pdl=True)
    for source in (prefill, decode):
        assert "_helion_mma_dag" in source and "tcgen05" not in source
        # The element pairs stay scalar ops: mul/add/sub.rn.f32x2 are sm_100+
        # PTX (a B200's warp source of these configs packs them).
        assert "f32x2" not in source
        # The ring is sized to the device's opt-in shared memory (an A100's
        # is 163 KiB, a B200's or an H100's 227 KiB).
        (smem,) = re.findall(r"alloc_smem\(cutlass\.Uint8, (\d+),", source)
        assert 0 < int(smem) <= model.smem_capacity_bytes
    # griddepcontrol needs sm_90: an A100's kernel drops the dependent-launch
    # markers the config asks for, and launches without them.
    sm90 = model.capability is not None and model.capability >= (9, 0)
    assert ("griddepcontrol" in decode) is sm90
    if sm90:
        # The dependency wait and the trigger for the next launch.
        assert decode.count("griddepcontrol_wait(") == 1
        assert decode.count("griddepcontrol_launch_dependents(") == 1
    assert ("_helion_cute_use_pdl = True" in decode) is sm90
    if not sm90:
        # Bulk tensor copies (TMA) and their tensor maps need sm_90 as well.
        for source in (prefill, decode):
            assert "cp_async_bulk" not in source and "TensorMap" not in source


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_TARGETS))
def test_warp_kernels_compile_for_the_device(name: str, tmp_path: Path) -> None:
    """Compile the two kernels the test above renders through the CuTe DSL
    for the device's target, without a GPU: PTX of that target, warp MMAs
    and no tensor-memory instruction."""
    model, arch = _TARGETS[name]
    assert model.num_sm is not None
    for label, source in (
        ("prefill", _source(name, _PREFILL)),
        ("decode", _source(name, _DECODE, pdl=True)),
    ):
        directory = tmp_path / label
        directory.mkdir()
        # A stem of its own: a generated module is loaded under its stem.
        path = directory / f"paged_attention_{name}_{label}.py"
        path.write_text(source)
        module = load_generated_module(path)
        launcher = compile_only_launcher(num_sm=model.num_sm, dump_dir=directory)
        with _target(name, compile_for=True):
            module.paged_attention_kernel(*_arguments(), _launcher=launcher)
        (ptx,) = directory.rglob("*.ptx")
        text = ptx.read_text()
        assert re.search(rf"^\.target {arch}$", text, re.MULTILINE), label
        assert "mma.sync.aligned" in text, label
        assert "tcgen05" not in text, label
