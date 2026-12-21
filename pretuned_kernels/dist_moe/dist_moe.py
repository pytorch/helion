"""Dist-MoE's Helion kernels for the GB300 (sm103) -- Helion CuTe backend.

The kernels are those of ``helion.dist_moe.kernels``: the routing and
peer movers, the BF16 grouped projections and SwiGLU / SiTU-GLU gates, and the
MXFP8 and NVFP4 block-scaled projections, quantizers and gates of Dist-MoE's
expert-parallel MoE layer.  This entry does not define them again.  It compiles
each binding with its captured settings and current stored config
(``helion.dist_moe._bindings``). An example call is

    pretuned("helion_grouped._project_mma")(a, weight, offsets, out)

This call finds its binding by the layout of its arguments on the GPU that
holds them.  A call without a stored binding raises ``LookupError``: the
kernels' own modules hold them with their declared configs.

The cells ran on a GB300, most bindings with the config a search selected
there (the sm103 file's docstring).  The entry has no file for another
compute capability: there ``main()`` is skipped and ``pretuned`` finds no
binding.

``main()`` runs every stored binding of the kernels that have a reference
(``_dist_moe_ref_*.py``: inputs for a binding's layout and the eager PyTorch
program of the kernel). It checks each binding against eager PyTorch and
times it with CUDA graphs. For a skipped recomputation, it checks the
recorded input, then checks and times the matching active input when one
is available. Dist-MoE benchmarks the complete layer
against its native kernels across two ranks.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path
from helion.dist_moe._bindings import find_pretuned_kernel
from helion.dist_moe._bindings import heuristic as _heuristic
from helion.dist_moe._bindings import kernel_of

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from helion.dist_moe._bindings import Binding

_HERE = Path(__file__).resolve().parent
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
    return _heuristic(device, _HERE)


def pretuned(kernel: str) -> Callable[..., object]:
    """The pretuned kernel ``kernel`` (``<module>.<kernel>`` of
    ``helion.dist_moe.kernels``): a call with the complete positional
    arguments of a stored binding runs the kernel with that binding's settings
    and config."""

    def call(*args: object) -> object:
        # Preserve the original positional calls from before these two
        # publishers accepted optional peer destinations.
        if (kernel, len(args)) in (
            ("helion_mxfp8_batched._quant_mx_route_words", 6),
            ("helion_nvfp4_wire._quant_nv_routes_into_wire", 9),
        ):
            args = (*args, None, None)
        selected = find_pretuned_kernel(kernel, args, _HERE)
        if selected is None:
            raise LookupError(
                f"{kernel}: no stored binding for the arguments of this call on "
                "this GPU"
            )
        return selected(*args)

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
    written_rows: torch.Tensor | None = None,
) -> None:
    assert actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    if written_rows is not None:
        assert (
            written_rows.dtype == torch.bool and written_rows.shape == actual.shape[:1]
        ), name
        untouched = ~written_rows
        assert torch.equal(_bits(actual[untouched]), _bits(expected[untouched])), (
            f"{name}: an unowned row changed"
        )
        actual, expected = actual[written_rows], expected[written_rows]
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
    chosen = find_pretuned_kernel(binding.name, ran.values, _HERE)
    if chosen is not kernel_of(binding):
        raise AssertionError(
            f"{binding.name}: live arguments did not select the benchmark preset"
        )
    result = chosen(*ran.values)
    wanted = program()
    tolerance = reference.tolerances(ran)
    written_rows = reference.written_rows(expected)
    for name, got, want in zip(ran.names, ran.values, expected.values, strict=True):
        if name in addresses:
            assert torch.equal(got, addresses[name]), (
                f"{binding.name}: the kernel wrote the addresses of {name}"
            )
        elif isinstance(got, torch.Tensor):
            _compare(
                f"{binding.name}: {name}",
                got,
                want,
                tolerance.get(name),
                written_rows.get(name),
            )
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
    for i, (got, want) in enumerate(zip(got_results, want_results, strict=True)):
        _compare(
            f"{binding.name}: result{i}",
            got,
            want,
            tolerance.get("result"),
            written_rows.get(f"result{i}"),
        )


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
        label = f"{row.name} ({row.cell}, {row.binding})"
        try:
            check(row, device)
            timed = REFERENCES[row.name].timing_binding(row)
            if timed is None:
                if verbose:
                    print(f"dist_moe: {label} has no active timing input")
                continue
            if timed is not row:
                check(timed, device)
        except (helion.exc.BackendUnsupported, helion.exc.InvalidConfig) as error:
            print(f"dist_moe: {label} is declined on this GPU: {type(error).__name__}")
            continue
        checked.append(timed)
    rows = checked
    if not referenced:
        return {"skipped": "no kernel of this GPU's bindings has a reference"}
    if not rows:
        return {
            "skipped": f"none of the {referenced} referenced bindings has a supported "
            "config and active timing input on this GPU"
        }

    def make_calls(binding: Binding) -> tuple:
        reference = REFERENCES[binding.name]
        ran, baseline = (_bindings.Arguments(binding, device) for _ in range(2))
        reference.fill(ran, SEED)
        reference.fill(baseline, SEED)
        kernel = kernel_of(binding)
        # One step can call the same kernel with several operand layouts.
        label = f"{binding.name.removeprefix('helion_')} {binding.cell} {binding.binding[:8]}"
        for name in reference.pointer_fields:
            label += f" {name}={ran[name].numel()}"
        return (
            lambda: kernel(*ran.values),
            [("torch_eager", reference.eager(baseline))],
            f"{label:<128s}",
        )

    return run_sweep(
        rows,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'kernel and cell':<128s}",
    )


if __name__ == "__main__":
    main()
