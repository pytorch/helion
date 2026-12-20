"""The MMA dataflow owner's TMA routes on devices below sm_90.

The warp mode's ``cute_mma_dag_loads='tma'`` fetches its ring tiles by bulk
tensor copies, its ``mbarrier`` slot release hands those tiles' slots back,
and ``cute_mma_dag_store='tma'`` writes the staged snapshots by bulk tensor
stores: sm_90 instructions, which libNVVM refuses for sm_80.  Against the
A100 model (capability (8, 0)) and the sm_86 and sm_89 models the search
offers the packet loads alone and a config naming the TMA routes
normalizes to the packets; against the H100 model (capability (9, 0)) the
routes stay.  The kernels' ring tiles are tiles a tensor map can fetch:
examples/mamba2_chunk_scan.py and the delta rule's state pass, whose carry
snapshot a bulk tensor store can write.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.target_facts import A100
from helion._compiler.cute.target_facts import H100
from helion._compiler.cute.target_facts import RTX5090
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import compile_only_launcher
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import offline_dsl_arch
from helion._testing.cute_codegen import warp_only_mma_support
from helion._testing.cute_mma_dag import CPU_DEVICE
from helion.experimental import linear_attention

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# The devices below sm_90 the gate covers: the A100 (capability (8, 0),
# 163 KiB of opt-in shared memory per CTA) and two 99 KiB parts, an RTX A6000
# (8, 6) and an RTX 4090 (8, 9), modelled on the RTX 5090's shared memory as
# helion._testing.cute_sm120.sm89_render_target models the RTX 4090.  The
# H100 is the first device with the TMA routes.
_TARGETS = {
    "a100": A100,
    "sm86": dataclasses.replace(
        RTX5090, capability=(8, 6), num_sm=84, hardware_name="NVIDIA RTX A6000"
    ),
    "sm89": dataclasses.replace(
        RTX5090,
        capability=(8, 9),
        num_sm=128,
        hardware_name="NVIDIA GeForce RTX 4090",
    ),
    "h100": H100,
}
_KEYS = ("cute_mma_dag_loads", "cute_mma_dag_slot_release", "cute_mma_dag_store")


def _empty(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16, device=CPU_DEVICE)


def _chunk_scan() -> tuple[Callable[..., object], tuple[object, ...]]:
    batch, heads, groups, seq, d, ds, chunk = 2, 8, 2, 1024, 64, 64, 64
    chunks = seq // chunk
    fn = import_example("mamba2_chunk_scan").helion_mamba2_chunk_scan_kernel.fn
    return fn, (
        _empty(batch, chunks, groups, chunk, chunk),
        _empty(batch, seq, heads, d),
        _empty(batch, heads, chunks, chunk),
        _empty(batch, heads, chunks, chunk),
        _empty(batch, seq, groups, ds),
        _empty(batch, chunks, heads, d, ds),
        _empty(heads),
    )


def _delta_state() -> tuple[Callable[..., object], tuple[object, ...]]:
    bh, n, c, d, dv = 2, 8, 64, 128, 128
    fn = linear_attention.chunk_fwd_h_delta_helion.fn
    return fn, (
        _empty(bh, n, c, d),
        _empty(bh, n, c, d),
        _empty(bh, n, c, dv),
        _empty(bh, d, dv),
        None,
        None,
        False,
        False,
        False,
    )


# Each kernel, its warp tile (one the 99 KiB parts hold at two stages) and
# whether it stages a loop carry snapshot (the store route's subject).
_KERNELS = {
    "chunk_scan": (_chunk_scan, [16, 64, 64], False),
    "delta_state": (_delta_state, [32], True),
}


def _tma_config(kernel: str) -> helion.Config:
    """A warp config of ``kernel`` naming every TMA route of the mode."""
    return helion.Config(
        block_sizes=_KERNELS[kernel][1],
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=2,
        cute_mma_dag_loads="tma",
        cute_mma_dag_slot_release="mbarrier",
        cute_mma_dag_store="tma",
    )


@contextlib.contextmanager
def _target(name: str, *, compile_for: bool = False) -> Iterator[None]:
    with cpu_render_target(
        _TARGETS[name],
        mma_support=warp_only_mma_support(),
        forbid_native=not compile_for,
    ):
        if compile_for:
            with offline_dsl_arch("sm_80"):
                yield
        else:
            yield


@functools.cache
def _bound(kernel: str, name: str) -> BoundKernel[object]:
    model = _TARGETS[name]
    assert model.num_sm is not None
    fn, args = _KERNELS[kernel][0]()
    with _target(name):
        return cpu_bind(
            helion.kernel(fn, backend="cute", static_shapes=True),
            args,
            capability=model.capability,
            num_sm=model.num_sm,
        )


@functools.cache
def _source(kernel: str, name: str) -> str:
    with _target(name):
        return _bound(kernel, name).to_code(_tma_config(kernel))


@pytest.mark.parametrize("name", list(_TARGETS))
@pytest.mark.parametrize("kernel", list(_KERNELS))
def test_the_warp_mode_takes_tma_from_sm90(kernel: str, name: str) -> None:
    capability = _TARGETS[name].capability
    assert capability is not None
    sm90 = capability >= (9, 0)
    snapshot = _KERNELS[kernel][2]
    bound = _bound(kernel, name)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is None and facts.tma_ring
    assert spec.cute_mma_dag_loads is not None
    assert spec.cute_mma_dag_loads.choices == (("tma", "lane") if sm90 else ("lane",))
    assert (spec.cute_mma_dag_slot_release is not None) is sm90
    with _target(name), bound.env:
        default = dict(spec.default_config())
        normalized = dict(spec.normalized_config(_tma_config(kernel)))
    assert default["cute_mma_dag_loads"] == ("tma" if sm90 else "lane")
    assert {key: normalized[key] for key in _KEYS} == (
        {
            "cute_mma_dag_loads": "tma",
            "cute_mma_dag_slot_release": "mbarrier",
            "cute_mma_dag_store": "tma" if snapshot else "staged",
        }
        if sm90
        else {
            "cute_mma_dag_loads": "lane",
            "cute_mma_dag_slot_release": "barrier",
            "cute_mma_dag_store": "staged",
        }
    )
    source = _source(kernel, name)
    assert "_helion_mma_dag" in source
    assert ("cp_async_bulk_tensor_shared_cta_global" in source) is sm90
    assert ("cp_async_bulk_tensor_global_shared_cta" in source) is (sm90 and snapshot)
    assert ("cuda.TensorMap" in source) is sm90


@pytest.mark.slow
@pytest.mark.parametrize("kernel", list(_KERNELS))
def test_the_a100_warp_kernels_compile_for_sm80(kernel: str, tmp_path: Path) -> None:
    """The A100 render of the TMA config compiles through the CuTe DSL for
    sm_80 without a GPU: cp.async packets, no bulk tensor copy."""
    assert A100.num_sm is not None
    path = tmp_path / f"{kernel}_a100.py"
    path.write_text(_source(kernel, "a100"))
    module = load_generated_module(path)
    launcher = compile_only_launcher(num_sm=A100.num_sm, dump_dir=tmp_path)
    _fn, args = _KERNELS[kernel][0]()
    with _target("a100", compile_for=True):
        getattr(module, _bound(kernel, "a100").kernel.name)(*args, _launcher=launcher)
    (ptx,) = tmp_path.rglob("*.ptx")
    text = ptx.read_text()
    assert re.search(r"^\.target sm_80$", text, re.MULTILINE)
    assert "cp.async.cg.shared.global" in text
    assert "cp.async.bulk" not in text
