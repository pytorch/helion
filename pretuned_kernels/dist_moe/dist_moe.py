"""Dist-MoE's Helion kernels for the GB300 (sm103) -- Helion CuTe backend.

The kernels are those of ``benchmarks/cute/dist_moe/kernels``: the routing and
peer movers, the BF16 grouped projections and SwiGLU / SiTU-GLU gates, and the
MXFP8 and NVFP4 block-scaled projections, quantizers and gates of Dist-MoE's
expert-parallel MoE layer.  This entry does not define them again.  It compiles
each with the settings and the config that Dist-MoE's benchmark cells ran a
binding with (``_dist_moe_bindings.py``, ``bindings/``), and calls it:

    pretuned("helion_grouped._project_mma")(a, weight, offsets, out)

looks the call's binding up by the layout of its arguments, on the GPU that
holds them.  A call without a stored binding raises ``LookupError``: the
kernels' own modules hold them with their declared configs.

The cells ran on a GB300, most bindings with the config a search selected
there (the sm103 file's docstring).  The entry has no file for another
compute capability: there ``main()`` is skipped and ``pretuned`` finds no
binding.

``main()`` runs every stored binding of the kernels that have a reference
(``_dist_moe_ref_*.py``: inputs for a binding's layout and the eager PyTorch
program of the kernel).  It checks the kernel against the program, then times
both under CUDA graphs.  The baseline is eager PyTorch, not Dist-MoE's native
kernels: those and the host code that launches the layer across two ranks are
Dist-MoE's.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._hardware import get_hardware_info
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from pretuned_kernels.dist_moe._dist_moe_bindings import Binding

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_REPO) not in sys.path:
    # The kernels import as ``benchmarks.cute.dist_moe.kernels``.
    sys.path.insert(0, str(_REPO))

_bindings = import_path(_HERE / "_dist_moe_bindings.py")
for _path in sorted(_HERE.glob("_dist_moe_ref_*.py")):
    import_path(_path)

REFERENCES = _bindings.REFERENCES
# The inputs of main() are a function of this seed.
SEED = 0


def heuristic(device: torch.device) -> ModuleType | None:
    """The heuristic module of the GPU ``device``, or None: the file beside
    this one that is named for that GPU's compute capability.  No file of
    another capability stands in: a config that compiles for one kind of GPU
    need not compile for another.  A device that is no CUDA GPU has none."""
    if device.type != "cuda":
        return None
    hardware = get_hardware_info(device)
    path = _HERE / (
        f"_helion_aot_dist_moe_{hardware.device_kind}_{hardware.compute_capability}.py"
    )
    return import_path(path) if path.exists() else None


def _device(args: tuple[object, ...]) -> torch.device:
    for value in args:
        if isinstance(value, torch.Tensor):
            return value.device
    raise LookupError("a call without a tensor argument names no GPU")


def pretuned(kernel: str) -> Callable[..., object]:
    """The pretuned kernel ``kernel`` (``<module>.<kernel>`` of
    ``benchmarks/cute/dist_moe/kernels``): a call with the complete positional
    arguments of a stored binding runs the kernel with that binding's settings
    and config."""

    def call(*args: object) -> object:
        module = heuristic(_device(args))
        binding = None if module is None else module.binding_dist_moe(kernel, *args)
        if binding is None:
            raise LookupError(
                f"{kernel}: no stored binding for the arguments of this call on "
                "this GPU"
            )
        return _bindings.kernel_of(binding)(*args)

    return call


def _result_tensors(result: object) -> list[torch.Tensor]:
    if isinstance(result, torch.Tensor):
        return [result]
    if isinstance(result, (tuple, list)):
        return [item for item in result if isinstance(item, torch.Tensor)]
    return []


_WORDS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """The elements as integers of their width: equal integers are equal
    bits, the sign of a zero, the payload of a NaN and the byte of a bool
    included."""
    if tensor.dtype.is_floating_point or tensor.dtype == torch.bool:
        return tensor.contiguous().view(_WORDS[tensor.dtype.itemsize])
    return tensor


def _compare(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    tolerance: tuple[float, float] | None,
) -> None:
    assert actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    if tolerance is None:
        assert torch.equal(_bits(actual), _bits(expected)), (
            f"{name}: the kernel and the eager program differ"
        )
        return
    rtol, atol = tolerance
    torch.testing.assert_close(
        actual.double(), expected.double(), rtol=rtol, atol=atol, msg=name
    )


def _outside(memory: torch.Tensor, fields: list[torch.Tensor]) -> list[tuple[int, int]]:
    """The byte ranges of ``memory`` that none of ``fields`` covers."""
    spans = []
    for view in fields:
        assert view.is_contiguous()
        start = view.data_ptr() - memory.data_ptr()
        spans.append((start, start + view.numel() * view.dtype.itemsize))
    gaps, at = [], 0
    for start, stop in sorted(spans):
        if at < start:
            gaps.append((at, start))
        at = max(at, stop)
    if at < memory.numel():
        gaps.append((at, memory.numel()))
    return gaps


def _inside(memory: torch.Tensor, view: torch.Tensor) -> bool:
    start = view.data_ptr() - memory.data_ptr()
    return start >= 0 and start + view.numel() * view.dtype.itemsize <= memory.numel()


def check(binding: Binding, device: torch.device | str = "cuda") -> None:
    """Run the binding's kernel and its eager program on the same inputs and
    compare what each leaves: every tensor argument, the bytes behind every
    address argument, the reference's ``extra`` tensors and the result.
    Memory that a reference names in ``viewed`` is compared field by field
    (``views``), and bit for bit outside its fields.  A tensor of device
    addresses differs between the two sets of arguments: the kernel must
    leave it as it was."""
    reference = REFERENCES[binding.name]
    if binding.has_pointers and not reference.writes_pointers:
        raise RuntimeError(
            f"{binding.name}: the binding reads device addresses from a tensor "
            "and its reference does not write them"
        )
    ran, expected = (_bindings.Arguments(binding, device) for _ in range(2))
    reference.fill(ran, SEED)
    reference.fill(expected, SEED)
    program = reference.eager(expected)
    addresses = {
        name: value.clone()
        for name, value in zip(ran.names, ran.values, strict=True)
        if isinstance(value, torch.Tensor) and ran.holds_pointers(name)
    }
    result = _bindings.kernel_of(binding)(*ran.values)
    wanted = program()
    tolerance = reference.tolerances(ran)
    for name, got, want in zip(ran.names, ran.values, expected.values, strict=True):
        if name in addresses:
            assert torch.equal(got, addresses[name]), (
                f"{binding.name}: the kernel wrote the addresses of {name}"
            )
        elif isinstance(got, torch.Tensor):
            _compare(f"{binding.name}: {name}", got, want, tolerance.get(name))
    assert ran.extra.keys() == expected.extra.keys(), binding.name
    memory = {**ran.regions, **ran.extra}
    wanted_memory = {**expected.regions, **expected.extra}
    assert len(memory) == len(ran.regions) + len(ran.extra), binding.name
    got_views, want_views = reference.views(ran), reference.views(expected)
    assert got_views.keys() == want_views.keys(), binding.name
    for name, got in memory.items():
        want = wanted_memory[name]
        if name not in reference.viewed:
            _compare(f"{binding.name}: {name}", got, want, tolerance.get(name))
            continue
        fields = [view for view in got_views.values() if _inside(got, view)]
        for start, stop in _outside(got, fields):
            _compare(
                f"{binding.name}: {name}, bytes {start} to {stop} outside its fields",
                got[start:stop],
                want[start:stop],
                None,
            )
    for name, got in got_views.items():
        assert any(_inside(memory[owner], got) for owner in reference.viewed), name
        _compare(f"{binding.name}: {name}", got, want_views[name], tolerance.get(name))
    got_results = _result_tensors(reference.written(ran, result))
    want_results = _result_tensors(reference.written(expected, wanted))
    assert len(got_results) == len(want_results), binding.name
    for got, want in zip(got_results, want_results, strict=True):
        _compare(f"{binding.name}: result", got, want, tolerance.get("result"))


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return True


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    device = torch.device("cuda")
    module = heuristic(device)
    if module is None:
        return {"skipped": "no stored bindings for this GPU"}
    rows = [row for row in module.TABLE.rows if row.name in REFERENCES]
    if verbose:
        missing = sorted({row.name for row in module.TABLE.rows} - set(REFERENCES))
        print(
            f"dist_moe: {len(rows)} of {len(module.TABLE.rows)} stored bindings "
            f"have a reference; kernels without one: {', '.join(missing) or 'none'}"
        )
    # The check comes first, for every binding: the kernel against its eager
    # program.  A binding whose stored config the backend declines on this GPU
    # is left out of the timing by name.
    checked = []
    referenced = len(rows)
    for row in rows:
        try:
            check(row, device)
        except (helion.exc.BackendUnsupported, helion.exc.InvalidConfig) as error:
            print(
                f"dist_moe: {row.name} ({row.cell}) is declined on this GPU: "
                f"{type(error).__name__}"
            )
            continue
        checked.append(row)
    rows = checked
    if not referenced:
        return {"skipped": "no kernel of this GPU's bindings has a reference"}
    if not rows:
        return {
            "skipped": "the backend declines the stored config of each of the "
            f"{referenced} bindings that have a reference on this GPU"
        }

    def make_calls(binding: Binding) -> tuple:
        reference = REFERENCES[binding.name]
        ran, baseline = (_bindings.Arguments(binding, device) for _ in range(2))
        reference.fill(ran, SEED)
        reference.fill(baseline, SEED)
        kernel = _bindings.kernel_of(binding)
        label = f"{binding.name.removeprefix('helion_')} {binding.cell}"
        return (
            lambda: kernel(*ran.values),
            [("torch_eager", reference.eager(baseline))],
            f"{label:<96s}",
        )

    return run_sweep(
        rows,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'kernel and cell':<96s}",
    )


if __name__ == "__main__":
    main()
