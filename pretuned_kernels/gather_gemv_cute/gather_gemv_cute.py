"""Gather + GEMV for Blackwell (sm100, sm103) -- Helion CuTe backend.

The kernel is ``gather_gemv`` of ``examples/gather_gemv.py``, the kernel that
TritonBench runs as gather_gemv (``w[idx].to(x.dtype) @ x``: the matrix-vector
products of Mixtral's selected experts, the primary kernel of that model by the
benchmark's account).  This entry does not define it again.  It compiles the
example's function for the CuTe backend with the checked-in configs of the
benchmark's inputs: int8 weights of eight S x S matrices, two 64-bit indices
and a bfloat16 vector, for S from 2048 to 16384.  With each of them the kernel
streams the gathered int8 rows through a ring of cp.async stages into MMA
fragments.  Any other input searches as the example's kernel does, among them
weights or a vector whose data starts off a 16-byte boundary: the ring loads
16-byte packets, and the same configs compile without it there.

``main()`` times what the benchmark times, the benchmark's own tensors under
CUDA graphs, against ``torch.compile`` of the eager expression, which is the
fastest of the benchmark's implementations, and against the same example on
Helion's Triton backend with the configs that its own cold searches selected
on the GPU that runs the benchmark, which on a B200 is faster than that at
the three larger inputs.  The eager expression itself is no timed baseline:
it copies the gathered matrices and converts the copy before it multiplies.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

_PRETUNED_KERNELS = Path(__file__).resolve().parents[1]
_example = import_path(_PRETUNED_KERNELS.parent / "examples" / "gather_gemv.py")
_example_kernel = import_path(_PRETUNED_KERNELS / "_example_kernel.py")

# The example accumulates with ``acc += hl.dot(...)``, which Helion remarks on
# at every compile of the kernel.
_QUIET = [helion.exc.TiledKMatmulAccumulationWarning]

gather_gemv_cute = _example_kernel.pretuned_cute_kernel(
    _example.gather_gemv, __file__, ignore_warnings=_QUIET
)

# The inputs of TritonBench's gather_gemv: the size S of a matrix.  The weights
# are MATRICES matrices of S x S int8, of which a call gathers GATHERED.
SHAPES = [2048, 4096, 8192, 16384]
MATRICES = 8
GATHERED = 2

# The config that a cold full autotune of the example selected on a B200 for
# each input under HELION_BACKEND=triton: the "helion_triton" baseline on a
# B200. _TRITON_CONFIGS_GB300 is the same for a GB300 (its own cold searches).
_TRITON_CONFIGS = {
    2048: {
        "block_sizes": [8, 256],
        "indexing": ["pointer", "pointer", "pointer", "tensor_descriptor"],
        "load_eviction_policies": ["", "", "last"],
        "num_stages": 5,
        "num_warps": 1,
        "pid_type": "flat",
        "range_flattens": [None, None],
        "range_multi_buffers": [None, False],
        "range_num_stages": [0, 0],
        "range_unroll_factors": [0, 0],
        "range_warp_specializes": [None, None],
    },
    4096: {
        "block_sizes": [32, 256],
        "indexing": [
            "tensor_descriptor",
            "tensor_descriptor",
            "tensor_descriptor",
            "tensor_descriptor",
        ],
        "load_eviction_policies": ["last", "", "last"],
        "num_stages": 4,
        "num_warps": 2,
        "pid_type": "flat",
        "range_flattens": [None, False],
        "range_multi_buffers": [None, True],
        "range_num_stages": [0, 4],
        "range_unroll_factors": [0, 0],
        "range_warp_specializes": [None, False],
    },
    8192: {
        "block_sizes": [32, 256],
        "indexing": ["pointer", "pointer", "pointer", "pointer"],
        "load_eviction_policies": ["", "", ""],
        "num_stages": 5,
        "num_warps": 2,
        "pid_type": "flat",
        "range_flattens": [None, None],
        "range_multi_buffers": [None, None],
        "range_num_stages": [0, 0],
        "range_unroll_factors": [0, 1],
        "range_warp_specializes": [None, None],
    },
    16384: {
        "block_sizes": [64, 256],
        "indexing": ["pointer", "pointer", "tensor_descriptor", "pointer"],
        "load_eviction_policies": ["last", "", "first"],
        "num_stages": 4,
        "num_warps": 1,
        "pid_type": "flat",
        "range_flattens": [None, None],
        "range_multi_buffers": [None, None],
        "range_num_stages": [0, 1],
        "range_unroll_factors": [0, 0],
        "range_warp_specializes": [None, None],
    },
}

_TRITON_CONFIGS_GB300 = {
    2048: {
        "atomic_indexing": [],
        "block_sizes": [8, 256],
        "host_tensor_descriptors": False,
        "indexing": ["pointer", "pointer", "tensor_descriptor", "pointer"],
        "load_eviction_policies": ["last", "last", ""],
        "num_stages": 6,
        "num_warps": 1,
        "pid_type": "flat",
        "range_flattens": [None, True],
        "range_multi_buffers": [None, False],
        "range_num_stages": [0, 3],
        "range_unroll_factors": [0, 1],
        "range_warp_specializes": [None, False],
    },
    4096: {
        "atomic_indexing": [],
        "block_sizes": [32, 256],
        "host_tensor_descriptors": True,
        "indexing": [
            "pointer",
            "tensor_descriptor",
            "tensor_descriptor",
            "pointer",
        ],
        "load_eviction_policies": ["last", "last", ""],
        "num_stages": 6,
        "num_warps": 2,
        "pid_type": "flat",
        "range_flattens": [None, True],
        "range_multi_buffers": [None, True],
        "range_num_stages": [0, 4],
        "range_unroll_factors": [0, 0],
        "range_warp_specializes": [None, False],
    },
    8192: {
        "atomic_indexing": [],
        "block_sizes": [32, 512],
        "host_tensor_descriptors": False,
        "indexing": [
            "pointer",
            "tensor_descriptor",
            "pointer",
            "tensor_descriptor",
        ],
        "load_eviction_policies": ["last", "first", "last"],
        "num_stages": 3,
        "num_warps": 1,
        "pid_type": "flat",
        "range_flattens": [None, None],
        "range_multi_buffers": [None, True],
        "range_num_stages": [0, 4],
        "range_unroll_factors": [0, 0],
        "range_warp_specializes": [None, None],
    },
    16384: {
        "atomic_indexing": [],
        "block_sizes": [64, 256],
        "host_tensor_descriptors": False,
        "indexing": [
            "pointer",
            "tensor_descriptor",
            "tensor_descriptor",
            "pointer",
        ],
        "load_eviction_policies": ["", "last", "last"],
        "num_stages": 3,
        "num_warps": 2,
        "pid_type": "flat",
        "range_flattens": [None, None],
        "range_multi_buffers": [None, False],
        "range_num_stages": [0, 0],
        "range_unroll_factors": [0, 1],
        "range_warp_specializes": [None, False],
    },
}


def _gather_gemv_torch(
    w: torch.Tensor, idx: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    return w[idx].to(x.dtype) @ x


def _inputs(size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The benchmark's tensors for one input.  It builds them with
    ``rand_strided``, which fills an integer tensor with zeros: the weights
    are zero and both indices name the first matrix."""
    w = torch.zeros((MATRICES, size, size), dtype=torch.int8, device="cuda")
    idx = torch.zeros((GATHERED,), dtype=torch.int64, device="cuda")
    x = torch.randn((size,), dtype=torch.bfloat16, device="cuda")
    return w, idx, x


def _triton_configs() -> dict[int, dict[str, object]]:
    """The Triton baseline's configs for the current GPU: the GB300 table's
    on an sm103 GPU, the B200 table's elsewhere (each input's tensors are
    on the current GPU)."""
    if torch.cuda.get_device_capability() == (10, 3):
        return _TRITON_CONFIGS_GB300
    return _TRITON_CONFIGS


def _helion_triton(size: int) -> Callable[..., torch.Tensor]:
    """The example's kernel on the Triton backend with the config of its own
    search for the input of ``size``."""
    return helion.kernel(
        _example.gather_gemv.fn,
        backend="triton",
        config=helion.Config(**_triton_configs()[size]),
        static_shapes=True,
        ignore_warnings=[*_example.gather_gemv.settings.ignore_warnings, *_QUIET],
    )


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return True


def _random_case(
    size: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Random weights and vector of the input of ``size`` (the benchmark's
    weights of zeros would hide a kernel that reads the wrong bytes), the last
    and the first matrix as the gathered ones (two indices that differ, so
    that a kernel which reads one matrix twice fails), and the result computed
    in float64."""
    w = torch.randint(
        -128, 128, (MATRICES, size, size), dtype=torch.int8, device="cuda"
    )
    gathered = [MATRICES - 1, 0]
    assert len(gathered) == GATHERED
    idx = torch.tensor(gathered, dtype=torch.int64, device="cuda")
    x = torch.randn((size,), dtype=torch.bfloat16, device="cuda")
    # One gathered matrix at a time: the float64 copy of both is 4 GiB at the
    # largest input.
    expected = torch.stack([w[matrix].double() @ x.double() for matrix in idx])
    return (w, idx, x), expected


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # The result is bfloat16: 8 bits of mantissa.
    assert actual.dtype == torch.bfloat16, actual.dtype
    torch.testing.assert_close(
        actual.double(),
        expected,
        rtol=0.02,
        atol=0.01 * expected.abs().max().item(),
    )


def correctness_check(shapes: list[int] | None = None) -> None:
    """Check the kernel against a float64 reference, with random weights and
    vector and the last and the first matrix gathered (``_random_case``)."""
    for size in SHAPES[:1] if shapes is None else shapes:
        args, expected = _random_case(size)
        _assert_close(gather_gemv_cute(*args), expected)


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    # As the benchmark compiles it, for each input by itself: with
    # ``dynamic=False`` a second size is compiled for that size, not as one
    # graph for every size.
    compiled = torch.compile(
        _gather_gemv_torch, mode="max-autotune-no-cudagraphs", dynamic=False
    )

    def make_calls(size: int) -> tuple:
        w, idx, x = _inputs(size)
        triton_kernel = _helion_triton(size)
        base_calls = [
            ("torch_compile", lambda: compiled(w, idx, x)),
            ("helion_triton", lambda: triton_kernel(w, idx, x)),
        ]
        for _name, call in base_calls:
            call()  # compile
        return lambda: gather_gemv_cute(w, idx, x), base_calls, f"{size:>6d}"

    return run_sweep(
        SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        verbose=verbose,
        shape_header=f"{'S':>6s}",
    )


if __name__ == "__main__":
    main()
