"""The CuTe dependent sweep fission (``cute_region_fission``): a column loop
whose slice store needs a reduction of the slice becomes two roots, the
reduction and a pointwise sweep over the rows and the columns.  The rewritten
kernels run in reference mode beside the kernels as written, and the loops
the rewrite is not proven or not meant for stay as they are.
``test_cute_dependent_sweep_fission_cuda.py`` checks the values on a GPU.
"""

from __future__ import annotations

import ast
import inspect
import linecache
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.dependent_sweep_fission import _candidate_source
from helion._compiler.cute.dependent_sweep_fission import _long
from helion._compiler.cute.dependent_sweep_fission import _starved
from helion._compiler.cute.state import cute_env_state
from helion._testing import sweep_fission_kernels as kernels
from helion._testing.cute_codegen import cpu_bind
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.cute.dependent_sweep_fission import DependentSweepFissionPlan
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only


def _arguments(name: str) -> tuple[object, ...]:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2048, 20, generator=generator).to(torch.bfloat16)
    if name in ("center_columns", "center_columns_inline"):
        return (x,)
    if name == "scale_columns":
        return (x, torch.rand(20, generator=generator) + 0.5)
    assert name == "center_planes"
    # The planes of ``g`` transposed, as a channels-first temporary is.
    g = torch.randn(16, 20, 128, generator=generator).permute(0, 2, 1)
    return (g, x, torch.rand(20, generator=generator), 0.25)


def _plan(
    kernel: Kernel[object], args: tuple[object, ...]
) -> tuple[BoundKernel[object], DependentSweepFissionPlan | None]:
    bound = cpu_bind(kernel, args)
    return bound, cute_env_state(bound.env).dependent_sweep_fission


def _rewritten(
    kernel: Kernel[object], plan: DependentSweepFissionPlan
) -> tuple[Callable[..., object], str]:
    """The kernel's function with the plan's body, and its source."""
    function = kernel.fn
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    definition = tree.body[0]
    assert isinstance(definition, ast.FunctionDef)
    definition.decorator_list = []
    definition.body = ast.parse(
        ast.unparse(ast.Module(body=list(plan.replacement_body), type_ignores=[]))
    ).body
    source = ast.unparse(ast.fix_missing_locations(tree))
    filename = f"<sweep fission of {function.__name__}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(function.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[function.__name__], source


@pytest.mark.parametrize(
    "name",
    ["center_columns", "center_columns_inline", "scale_columns", "center_planes"],
)
def test_the_rewritten_kernel_computes_the_kernel(name: str) -> None:
    kernel = getattr(kernels, name)
    args = _arguments(name)
    bound, plan = _plan(kernel, args)
    assert plan is not None
    assert len(bound.host_function.device_ir.root_ids) == 2
    function, source = _rewritten(kernel, plan)
    assert source.count("hl.barrier()") == 1
    assert source.count("hl.tile(") == 2
    written = helion.kernel(kernel.fn, static_shapes=True, ref_mode=RefMode.EAGER)
    rewritten = helion.kernel(function, static_shapes=True, ref_mode=RefMode.EAGER)
    expected, actual = written(*args), rewritten(*args)
    if isinstance(expected, torch.Tensor):
        expected, actual = (expected,), (actual,)
    assert len(expected) == len(actual)
    for want, got in zip(expected, actual, strict=True):
        assert want.dtype == got.dtype
        # The same loads and the same arithmetic an element: bit for bit.
        assert torch.equal(want, got)


def test_a_stored_reduction_is_read_back_from_its_output() -> None:
    _, plan = _plan(kernels.center_columns, _arguments("center_columns"))
    assert plan is not None
    _, source = _rewritten(kernels.center_columns, plan)
    sweep = source[source.index("hl.barrier()") :]
    assert "total = sums[_helion_sweep_tile_c]" in sweep
    assert "torch.sum" not in sweep
    assert "torch.empty" not in source[source.index("for tile_c") :]
    # The first root keeps what its store needs and no slice store.
    first = source[source.index("for tile_c") : source.index("hl.barrier()")]
    assert "sums[tile_c] = total" in first
    assert "out[" not in first


def test_an_unstored_reduction_goes_through_a_scratch_vector() -> None:
    _, plan = _plan(kernels.scale_columns, _arguments("scale_columns"))
    assert plan is not None
    _, source = _rewritten(kernels.scale_columns, plan)
    assert (
        "_helion_sweep_peak = torch.empty([columns], dtype=torch.float32, "
        "device=out.device)" in source
    )
    assert "_helion_sweep_peak[tile_c] = peak" in source
    sweep = source[source.index("hl.barrier()") :]
    assert "peak = _helion_sweep_peak[_helion_sweep_tile_c]" in sweep
    # The column values that the reduction feeds are computed again.
    assert "scale = weight[_helion_sweep_tile_c] / torch.maximum(peak" in sweep


def test_the_slice_over_a_load_by_position_takes_the_rows_tile() -> None:
    _, plan = _plan(kernels.center_planes, _arguments("center_planes"))
    assert plan is not None
    _, source = _rewritten(kernels.center_planes, plan)
    sweep = source[source.index("hl.barrier()") :]
    assert "row = _helion_sweep_rows.index[:, None]" in sweep
    assert "hl.arange" not in sweep
    assert "x[_helion_sweep_rows, _helion_sweep_tile_c]" in sweep


def test_the_roots_launch_one_after_the_other() -> None:
    bound, plan = _plan(kernels.center_columns, _arguments("center_columns"))
    assert plan is not None
    # Two launches with tiles of their own are the reference of the search:
    # the form the rewrite is for.
    assert bound.config_spec.allowed_pid_types[0] == "flat"
    config = bound.config_spec.default_config()
    assert config.config["pid_type"] == "flat"
    assert "_helion_cute_launches = 2" in bound.to_code(config)


def test_roots_that_cannot_launch_in_order_stay_one_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In one persistent launch behind a grid barrier the roots share a thread
    # block and lose to the loop as written.
    monkeypatch.setattr(
        "helion._compiler.cute.ordered_phases.ordered_phases_supported",
        lambda host, ir: False,
    )
    bound, plan = _plan(kernels.center_columns, _arguments("center_columns"))
    assert plan is None
    assert len(bound.host_function.device_ir.root_ids) == 1


# Each case is one condition of the rewrite, so the grid is one axis.
@pytest.mark.parametrize(
    ("name", "shape", "options"),
    [
        # The slice is the inner dimension: the blocks hold whole rows.
        ("center_rows", (2048, 20), {}),
        # The slice store does not need the reduction: one sweep as written.
        ("double_columns", (2048, 20), {}),
        # The stored tensor is the caller's and may be the input.
        ("center_columns_in_place", (2048, 20), {}),
        # No elementwise function of the slice.
        ("running_columns", (2048, 20), {}),
        # A second slice store sweeps a tensor of another length.
        ("center_columns_beside_a_longer_fill", (2048, 20), {}),
        # The tile's extent is Python of the user's, which the typed proof
        # would run a second time.
        ("center_columns_of_a_helper", (2048, 20), {}),
        # Line-wide blocks of 4096 fp32 columns fill the device.
        ("center_columns", (2048, 4096), {}),
        # One block's threads take the slice in one trip.
        ("center_columns", (1024, 20), {}),
        # The count of columns is not static.
        ("center_columns", (2048, 20), {"static_shapes": False}),
        # The setting is off.
        ("center_columns", (2048, 20), {"cute_region_fission": False}),
    ],
)
def test_other_loops_stay_as_written(
    name: str, shape: tuple[int, int], options: dict[str, object]
) -> None:
    kernel = getattr(kernels, name)
    if options:
        kernel = helion.kernel(
            kernel.fn,
            **{
                "backend": "cute",
                "static_shapes": True,
                "cute_region_fission": True,
                **options,
            },
        )
    x = torch.randn(*shape)
    args = (x, torch.empty_like(x)) if name == "center_columns_in_place" else (x,)
    bound, plan = _plan(kernel, args)
    assert plan is None
    assert len(bound.host_function.device_ir.root_ids) == 1


def test_the_source_gate_reads_the_extent_of_the_tile() -> None:
    """The gate runs ahead of the typed proof, which evaluates the kernel's
    source once more: a call of the user's is refused wherever it stands,
    the argument of ``hl.tile`` included."""

    def gate(kernel: Kernel[object]) -> bool:
        module = ast.parse(textwrap.dedent(inspect.getsource(kernel.fn)))
        definition = module.body[0]
        assert isinstance(definition, ast.FunctionDef)
        return _candidate_source(definition, kernel.fn.__globals__)

    assert gate(kernels.center_columns)
    assert not gate(kernels.center_columns_of_a_helper)


def test_a_slice_is_long_past_the_threads_of_a_block() -> None:
    assert not _long(1024)
    assert _long(1025)
    # (a count that is not static is not known to be long)
    assert not _long(None)


def test_few_columns_starve_a_grid_of_line_wide_blocks() -> None:
    # 116 bf16 columns are four lines; 4096 fp32 columns 256.
    assert _starved(116, 2, 152)
    assert not _starved(4096, 4, 152)
    assert _starved(4096, 4, 257)
    assert not _starved(152 * 32, 2, 152)
    assert _starved(152 * 32 - 1, 2, 153)
