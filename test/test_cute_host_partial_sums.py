"""A kernel that sums its own partial rows (``cute_host_paired_sum="epilogue"``).

The proof and the rendered host and device code are read on CPU; the ``cuda``
items run the kernels and compare the sums with the order of adds that the
device helpers document.
"""

from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING
from typing import ClassVar
from unittest.mock import Mock
from unittest.mock import patch
import warnings

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion._compiler.cute import host_partial_sums
from helion._compiler.cute.autotune.search_surface import host_sum_choices
from helion._compiler.cute.host_partial_sums import _MAX_ROWS
from helion._compiler.cute.pdl_defer_wait import DEFER_WAIT_ATTRIBUTE
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.tunable_fragments import load_host_function
from helion.autotuner.compiler_refinement import compiler_refinement_candidates
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime import default_cute_launcher
from helion.runtime.cute import partial_sums

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]
_KEY = "cute_host_paired_sum"
# The host names of a launch's counters, of its first workspace, and of the
# flag that says whether its sums are the kernel's.
_COUNTERS = "_helion_partial_sum_counters"
_ROWS = "_helion_partial_rows"
_KERNEL_SUMS = "_helion_partial_sums_in_kernel"
_SETTINGS = {
    "backend": "cute",
    "static_shapes": True,
    "autotune_effort": "none",
    "ignore_warnings": [helion.exc.TensorOperationInWrapper],
}


@helion.kernel(**_SETTINGS)
def _block_sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The shape of the norm backward examples: one partial row a block of
    rows, in a tensor that ``new_empty`` allocates."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = torch.empty_like(x)
    blocks = (x.size(0) + block - 1) // block
    partial = x.new_empty([blocks, n], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            values = x[rows, :].to(torch.float32)
            acc += values.sum(0)
            out[rows, :] = (values * 2).to(x.dtype)
        partial[cta.id, :] = acc
    return out, partial.sum(0)


@helion.kernel(**_SETTINGS)
def _two_sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    first = x.new_empty([blocks, n], dtype=torch.float32)
    second = x.new_empty([blocks, n], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        squares = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            values = x[rows, :].to(torch.float32)
            acc += values.sum(0)
            squares += (values * values).sum(0)
        first[cta.id, :] = acc
        second[cta.id, :] = squares
    # The first cast keeps the dtype and is the sum itself; the second is a
    # conversion of it.
    return first.sum(0).to(x.dtype), second.sum(0).to(torch.float16)


@helion.kernel(**_SETTINGS)
def _two_owners(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    first = x.new_empty([blocks, n], dtype=torch.float32)
    second = y.new_empty([blocks, n], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        other = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += x[rows, :].to(torch.float32).sum(0)
            other += y[rows, :].to(torch.float32).sum(0)
        first[cta.id, :] = acc
        second[cta.id, :] = other
    return first.sum(0), second.sum(0)


@helion.kernel(**_SETTINGS)
def _rewritten_text(
    x: torch.Tensor,
    width: hl.constexpr = 40,  # type: ignore[valid-type]
    scale: hl.constexpr = 2.0,  # type: ignore[valid-type]
) -> tuple[torch.Tensor, torch.Tensor]:
    """A binding and a site whose text codegen rewrites: the constexpr
    arguments are literals in the host code."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    out = torch.empty_like(x)
    blocks = (x.size(0) + block - 1) // block
    partial = x.new_empty([blocks, width], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            values = x[rows, :].to(torch.float32)
            acc += values.sum(0)
            out[rows, :] = (values * 2).to(x.dtype)
        partial[cta.id, :] = acc
    return out, partial.sum(0) * scale


@helion.kernel(**_SETTINGS)
def _computed_size(x: torch.Tensor) -> torch.Tensor:
    """A factory whose size calls a function: the rewrite leaves no such
    call out, so the binding keeps its statement."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    partial = x.new_empty([blocks, hl.specialize(x.size(1))], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += x[rows, :].to(torch.float32).sum(0)
        partial[cta.id, :] = acc
    return partial.sum(0)


# A tensor of the module: its rank is a constant of a binding, which does
# not key on it.
_PROBE = torch.empty(3, 4)


@helion.kernel(**_SETTINGS)
def _divided_size(x: torch.Tensor) -> torch.Tensor:
    """A factory whose size divides by a host value that a binding types as
    a nonzero constant: another tensor of that name has another rank, and a
    call as written then raises, so the binding keeps its statement."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    d = _PROBE.ndim
    partial = x.new_empty([blocks + 0 // d, n], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += x[rows, :].to(torch.float32).sum(0)
        partial[cta.id, :] = acc
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _reads_metadata(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The shape of RMS norm backward: the factory's size and the cast read
    the metadata of another parameter."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    partial = x.new_empty(
        [(x.size(0) + block - 1) // block, *w.shape], dtype=torch.float32
    )
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += (x[rows, :] * w[:]).to(torch.float32).sum(0)
        partial[cta.id, :] = acc
    return partial.sum(0).to(w.dtype)


@helion.kernel(**_SETTINGS)
def _rebound_parameter(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The tensor that allocates the rows, and whose dtype the cast reads,
    is a name that the body binds again: what the name holds where the
    launch fetches its state is not what every statement reads."""
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    partial = y.new_empty([blocks, n], dtype=torch.float32)
    y = x
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += y[rows, :].to(torch.float32).sum(0)
        partial[cta.id, :] = acc
    return partial.sum(0).to(y.dtype)


@helion.kernel(**_SETTINGS)
def _cute_partial_sum_state(a: torch.Tensor) -> torch.Tensor:
    """A kernel of a generated helper's name: its host code would call
    itself for the state."""
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _helper_named_parameter(
    a: torch.Tensor, _cute_partial_sum_empty_like: torch.Tensor
) -> torch.Tensor:
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j] + _cute_partial_sum_empty_like[i, j]
    return partial.sum(0)


@helion.kernel(**(_SETTINGS | {"static_shapes": False}))
def _dynamic_grid(x: torch.Tensor, n: int) -> torch.Tensor:
    """Rows of a constant count that a grid of a dynamic size stores: a call
    with ``n == 0`` launches nothing, and the host sums the rows as filled."""
    partial = x.new_ones((2, 4))
    for i in hl.grid(n):
        partial[i, :] = x[i, :]
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _zero_filled(x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    blocks = (x.size(0) + block - 1) // block
    partial = x.new_zeros([blocks, n], dtype=torch.float32)
    for cta in hl.tile(x.size(0), block_size=block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for rows in hl.tile(cta.begin, cta.end):
            acc += x[rows, :].to(torch.float32).sum(0)
        partial[cta.id, :] = acc
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _copy_sum(a: torch.Tensor) -> torch.Tensor:
    """The partial rows are the input's rows, so the sum is exactly the
    helper's order of adds over them."""
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _read_beside_the_sum(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(0), partial


@helion.kernel(**_SETTINGS)
def _summed_twice(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(0), partial.sum(0)


@helion.kernel(**_SETTINGS)
def _row_sums(a: torch.Tensor) -> torch.Tensor:
    partial = torch.empty_like(a)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(1)


@helion.kernel(**_SETTINGS)
def _half_rows(a: torch.Tensor) -> torch.Tensor:
    partial = torch.empty_like(a, dtype=torch.float16)
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j].to(torch.float16)
    return partial.sum(0)


@helion.kernel(**_SETTINGS)
def _callers_rows(a: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile(a.shape):
        partial[i, j] = a[i, j]
    return partial.sum(0)


def _config(bound: BoundKernel, tail: str) -> helion.Config:
    with bound.env:
        config = bound.env.config_spec.autotune_reference_config()
    config.config[_KEY] = tail
    return config


def _epilogue(bound: BoundKernel, **overrides: object) -> helion.Config:
    config = _config(bound, "epilogue")
    config.config.update(overrides)
    return config


def _host(module: ast.Module) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and not node.decorator_list
    )


def _kernel(module: ast.Module) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    )


def _calls(function: ast.FunctionDef, name: str) -> list[str]:
    return [
        ast.unparse(node)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name
    ]


def test_the_search_offers_the_sum_to_the_kernel() -> None:
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    spec = bound.config_spec
    assert spec.cute_host_partial_sum_available
    # No helper layout applies to this tail, so the knob has two choices: the
    # default leaves the sum to the host, and the first seed is the default
    # with the kernel's own sum.
    assert not spec.cute_host_paired_sum_available
    assert host_sum_choices(spec) == ("off", "epilogue")
    with bound.env:
        default = spec.default_config()
    assert default[_KEY] == "off"
    first = spec.compiler_seed_configs[0]
    assert first[_KEY] == "epilogue"
    assert {
        key for key in default.config if first.config[key] != default.config[key]
    } == {_KEY}


def test_the_search_ends_by_trying_its_structures_under_every_tail() -> None:
    """The tail does not depend on the kernel's structure, and a search
    visits few structures under each: the refinement after the search
    crosses the tail with the compiler pipeline on the structures it found."""
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    keys = bound.config_spec.search_surface.compiler_refinement_keys
    assert _KEY in keys
    parent = _config(bound, "off")
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        candidates = compiler_refinement_candidates(generation, [parent], keys)
    pipeline = "cute_compiler_pipeline"
    assert {
        (candidate.config.config[pipeline], candidate.config.config[_KEY])
        for candidate in candidates
    } == {("default", "epilogue"), ("opt2", "off"), ("opt2", "epilogue")}
    # Nothing but the two coordinates moves.
    for candidate in candidates:
        changed = {
            key
            for key in parent.config
            if candidate.config.config[key] != parent.config[key]
        }
        assert changed <= {pipeline, _KEY}


def test_a_kernel_whose_epilogue_writes_its_sums_defers_no_wait() -> None:
    # ``cute_pdl_defer_wait`` lets a kernel run ahead of its dependency wait
    # where the launcher knows what it writes.  The partial sums' output and
    # ticket are arguments the generated epilogue writes, through stores no
    # graph holds: a contract would call them read-only, and a kernel
    # behind this one could read the sum before it is written.
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    wait = "cute.arch.griddepcontrol_wait()"
    for tail, shaped in (("off", True), ("epilogue", False)):
        config = _config(bound, tail)
        config.config.update(cute_pdl=True, cute_pdl_defer_wait=True)
        code = bound.to_code(config)
        assert (f".{DEFER_WAIT_ATTRIBUTE} = " in code) is shaped, tail
        assert (f"!= 0:\n        {wait}" in code) is shaped, tail
        assert wait in code


def test_the_kernel_sums_the_rows_and_the_host_reads_its_output() -> None:
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    off = ast.parse(bound.to_code(_config(bound, "off")))
    assert "partial.sum(0)" in ast.unparse(_host(off))
    assert "_cute_partial_sum" not in ast.unparse(off)

    module = ast.parse(bound.to_code(_epilogue(bound)))
    host, kernel = _host(module), _kernel(module)
    text = ast.unparse(host)
    # One fetch a launch, where the host bound the rows: the counters, the
    # rows' workspace (12 blocks of the default 8 rows), the output's
    # prototype, and whether the launch's sums are the kernel's.  The binding
    # and the sum stay, for the launches that run them as written.
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert fetch == "_cute_partial_sum_state(x, ((12, 40),), (40,))"
    assert (
        f"{_COUNTERS}, {_ROWS}, _helion_partial_sum_like, {_KERNEL_SUMS} = {fetch}"
        in text
    )
    assert (
        f"partial = {_ROWS} if {_ROWS} is not None else "
        "x.new_empty([blocks, n], dtype=torch.float32)"
    ) in text
    # A fresh output a launch; a launch that runs as written was given one
    # in the prototype's place.
    assert (
        "_helion_partial_sum = _cute_partial_sum_empty_like(_helion_partial_sum_like)"
        f" if {_KERNEL_SUMS} else _helion_partial_sum_like"
    ) in text
    (launch,) = _calls(host, "_launcher")
    assert f"partial, _helion_partial_sum, {_COUNTERS}" in launch
    assert text.rstrip().endswith(
        f"return (out, _helion_partial_sum if {_KERNEL_SUMS} else partial.sum(0))"
    )
    # The epilogue is the kernel's last statement: every CTA arrives (a
    # helper waits for the others at most 65536 polls), and the helpers
    # count themselves, sum their chunks, and return the counters to zero.
    *_, flag, arrive, helpers = kernel.body
    assert "cute.arch.alloc_smem(cutlass.Int32, 2)" in ast.unparse(flag)
    assert ast.unparse(arrive) == (
        "partial_sum_helper = _cute_partial_sum_helper(partial_sum_ticket, "
        "partial_sum_flag, 64, 65536)"
    )
    assert isinstance(helpers, ast.If)
    assert ast.unparse(helpers.test) == "partial_sum_helper >= cutlass.Int32(0)"
    assert [ast.unparse(statement) for statement in helpers.body] == [
        "partial_sum_done = _cute_partial_sum_done(partial_sum_ticket)",
        "partial_sum_last = _cute_partial_sum_last(partial_sum_flag)",
        (
            "_cute_partial_column_sum_vector(partial, partial_sum, "
            "partial_sum_helper, partial_sum_last, 64, 0, 1)"
        ),
        "_cute_partial_sum_release(partial_sum_ticket, partial_sum_done, 64)",
    ]


def test_each_sum_of_a_launch_takes_its_turn_and_a_cast_of_its_dtype() -> None:
    bound = cpu_bind(_two_sums, (torch.empty(96, 40),))
    module = ast.parse(bound.to_code(_epilogue(bound)))
    host, kernel = _host(module), _kernel(module)
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert fetch == "_cute_partial_sum_state(x, ((12, 40), (12, 40)), (40, 40))"
    text = ast.unparse(host)
    assert f"first = {_ROWS} if {_ROWS} is not None else x.new_empty(" in text
    assert f"second = {_ROWS}_ if {_ROWS}_ is not None else x.new_empty(" in text
    # ``.to(x.dtype)`` of an FP32 sum returns the sum, so the output stands
    # for the cast as well; the FP16 cast stays.
    assert text.rstrip().endswith(
        f"return (_helion_partial_sum if {_KERNEL_SUMS} else "
        "first.sum(0).to(x.dtype), "
        f"(_helion_partial_sum_ if {_KERNEL_SUMS} else second.sum(0))"
        ".to(torch.float16))"
    )
    sums = _calls(kernel, "_cute_partial_column_sum_vector")
    assert [call.rsplit(", 64, ", 1)[1] for call in sums] == ["0, 2)", "1, 2)"]
    assert len(_calls(kernel, "_cute_partial_sum_helper")) == 1
    assert len(_calls(kernel, "_cute_partial_sum_release")) == 1


def test_rows_of_no_whole_vectors_take_the_scalar_sum() -> None:
    bound = cpu_bind(_block_sums, (torch.empty(96, 42),))
    kernel = _kernel(ast.parse(bound.to_code(_epilogue(bound))))
    assert not _calls(kernel, "_cute_partial_column_sum_vector")
    assert len(_calls(kernel, "_cute_partial_column_sum_scalar")) == 1


def test_a_workspace_stands_for_an_uninitialized_tensor_of_the_device_only() -> None:
    # ``new_zeros`` fills the rows, ``empty_like`` names no owner of the
    # device, and a size that calls a function, or divides by a value that
    # is no block size or constant, is not left unevaluated: each keeps its
    # statement, and the kernel still sums.
    for kernel, arguments, binding in (
        (_zero_filled, (torch.empty(96, 40),), "partial = x.new_zeros("),
        (_copy_sum, (torch.empty(17, 20),), "partial = torch.empty_like(a)"),
        (_computed_size, (torch.empty(96, 40),), "partial = x.new_empty([blocks, 40]"),
        (
            _divided_size,
            (torch.empty(96, 40),),
            "partial = x.new_empty([blocks + 0 // d, n], dtype=torch.float32)",
        ),
    ):
        bound = cpu_bind(kernel, arguments)
        host = _host(ast.parse(bound.to_code(_epilogue(bound))))
        text = ast.unparse(host)
        assert binding in text and _ROWS not in text
        if kernel is _divided_size:
            assert "d = _source_module._PROBE.ndim" in text
            assert text.count("_source_module._PROBE.ndim") == 1
        # The call reads the partial tensor that the binding allocated.
        (fetch,) = _calls(host, "_cute_partial_sum_state")
        assert fetch.startswith("_cute_partial_sum_state(partial, (), (")
        assert text.rstrip().endswith(
            f"return _helion_partial_sum if {_KERNEL_SUMS} else partial.sum(0)"
        )
    # Rows past the workspace's 8 MiB are allocated as written: 4096 rows of
    # 1024 FP32, one a block of one row.
    bound = cpu_bind(_block_sums, (torch.empty(4096, 1024),))
    host = _host(ast.parse(bound.to_code(_epilogue(bound, block_sizes=[1, 1]))))
    assert "partial = x.new_empty([blocks, n], dtype=torch.float32)" in ast.unparse(
        host
    )
    # The call is given the partial tensor that the host bound, with the
    # shape and strides that the kernel was built for.
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert fetch == (
        "_cute_partial_sum_state(partial, (), (1024,), (((4096, 1024), (1024, 1)),))"
    )
    # All of a launch's rows or none: tensors that two tensors allocate keep
    # their bindings, and the call reads both.
    bound = cpu_bind(_two_owners, (torch.empty(96, 40), torch.empty(96, 40)))
    host = _host(ast.parse(bound.to_code(_epilogue(bound))))
    text = ast.unparse(host)
    assert "first = x.new_empty(" in text and "second = y.new_empty(" in text
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert fetch == (
        "_cute_partial_sum_state((first, second), (), (40, 40), "
        "(((12, 40), (40, 1)), ((12, 40), (40, 1))))"
    )


def test_partial_row_allocation_evaluates_the_divisor_at_launch() -> None:
    x = torch.empty(64, 16)
    bound = cpu_bind(_divided_size, (x,))
    launcher = Mock()
    entry = load_host_function(bound, _epilogue(bound), launcher)
    # The binding saw a rank of two. A scalar in its place must still
    # trigger the division by zero before the kernel can run.
    with patch(f"{__name__}._PROBE", torch.empty(())), pytest.raises(ZeroDivisionError):
        entry(x)
    launcher.assert_not_called()


def test_the_fetch_is_given_every_tensor_the_rewrite_leaves_unread() -> None:
    # The workspace stands for a factory that reads ``x.size(0)`` and
    # ``w.shape``, and the output for a cast that reads ``w.dtype``: the
    # launch's fetch is given both tensors, the allocating one first.
    bound = cpu_bind(_reads_metadata, (torch.empty(96, 40), torch.empty(40)))
    host = _host(ast.parse(bound.to_code(_epilogue(bound))))
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert fetch == "_cute_partial_sum_state((x, w), ((12, 40),), (40,))"
    text = ast.unparse(host)
    assert f"partial = {_ROWS} if {_ROWS} is not None else x.new_empty(" in text
    assert text.rstrip().endswith(
        f"return _helion_partial_sum if {_KERNEL_SUMS} else partial.sum(0).to(w.dtype)"
    )
    # A name that the body binds again is not the tensor that the fetch
    # would read: the binding and the cast run as written, and the fetch
    # reads the partial tensor.
    bound = cpu_bind(_rebound_parameter, (torch.empty(96, 40), torch.empty(96, 40)))
    host = _host(ast.parse(bound.to_code(_epilogue(bound))))
    (fetch,) = _calls(host, "_cute_partial_sum_state")
    assert (
        fetch == "_cute_partial_sum_state(partial, (), (40,), (((12, 40), (40, 1)),))"
    )
    text = ast.unparse(host)
    assert "partial = y.new_empty([blocks, n], dtype=torch.float32)" in text
    assert text.rstrip().endswith(
        f"return (_helion_partial_sum if {_KERNEL_SUMS} else partial.sum(0))"
        ".to(y.dtype)"
    )
    # The dtype of a tensor that the body binds (no parameter): the cast runs.
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    assert host_partial_sums._stable_parameters(bound.host_function) == {"x"}


@pytest.mark.parametrize(
    ("kernel", "arguments"),
    [
        (_read_beside_the_sum, (torch.empty(17, 20),)),
        (_summed_twice, (torch.empty(17, 20),)),
        (_row_sums, (torch.empty(17, 20),)),
        (_half_rows, (torch.empty(17, 20),)),
        (_callers_rows, (torch.empty(17, 20), torch.empty(17, 20))),
    ],
)
def test_a_sum_the_kernel_cannot_take_has_no_such_choice(
    kernel: helion.Kernel, arguments: tuple[torch.Tensor, ...]
) -> None:
    # The host reads the rows beside the sum, sums them twice or along the
    # rows, the rows are FP16, or the caller owns them.
    bound = cpu_bind(kernel, arguments)
    assert not bound.config_spec.cute_host_partial_sum_available
    assert all(
        seed.get(_KEY, "off") != "epilogue"
        for seed in bound.config_spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="the epilogue sum requires a sum"):
        bound.to_code(_config(bound, "epilogue"))


# What the kernel binds or launches, where the test above varies what the host
# does with the rows: a generated helper's name as the kernel's own or as a
# parameter (the host code's import of the helper would be shadowed), a row
# count that no config changes and no sum takes, and a grid whose size an
# argument sets at run time (a call that launches nothing would leave the sum
# of the filled rows unwritten).
@pytest.mark.parametrize(
    ("kernel", "arguments"),
    [
        (_cute_partial_sum_state, (torch.empty(17, 20),)),
        (_helper_named_parameter, (torch.empty(17, 20), torch.empty(17, 20))),
        (_copy_sum, (torch.empty(_MAX_ROWS + 1, 4),)),
        (_dynamic_grid, (torch.empty(2, 4), 2)),
    ],
)
def test_a_kernel_the_lowering_cannot_serve_has_no_such_choice(
    kernel: helion.Kernel, arguments: tuple[object, ...]
) -> None:
    bound = cpu_bind(kernel, arguments)
    assert not bound.config_spec.cute_host_partial_sum_available
    assert all(
        seed.get(_KEY, "off") != "epilogue"
        for seed in bound.config_spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="the epilogue sum requires a sum"):
        bound.to_code(_config(bound, "epilogue"))


def test_statements_whose_text_codegen_rewrites_are_found() -> None:
    """Constexpr arguments are literals in the host code: the binding and
    the site are found by what they are, not by the text the proof read."""
    bound = cpu_bind(_rewritten_text, (torch.empty(96, 40), 40, 2.0))
    text = ast.unparse(_host(ast.parse(bound.to_code(_epilogue(bound)))))
    assert (
        f"partial = {_ROWS} if {_ROWS} is not None else "
        "x.new_empty([blocks, 40], dtype=torch.float32)"
    ) in text
    assert text.rstrip().endswith(
        f"return (out, (_helion_partial_sum if {_KERNEL_SUMS} else "
        "partial.sum(0)) * 2.0)"
    )


def test_the_grid_and_the_elements_are_bounded() -> None:
    def grid(text: str) -> object:
        return host_partial_sums._constant_grid(ast.parse(text, mode="eval").body)

    # The forms a launch grid takes: a tuple, a cluster's trailing dimension,
    # a quotient or a product of its one dimension.
    assert grid("(128,)") == (128,)
    assert grid("(*(12,), 2)") == (12, 2)
    assert grid("((128,)[0] // 2,)") == (64,)
    assert grid("((12,)[0] * 3,)") == (36,)
    assert grid("(n,)") is None and grid("(-(-n // 8),)") is None
    # The default config launches 12 CTAs that store 12 rows of 40.
    bound = cpu_bind(_block_sums, (torch.empty(96, 40),))
    config = _epilogue(bound)
    assert host_partial_sums._MAX_CTAS == 1 << 24
    with patch.object(host_partial_sums, "_MAX_CTAS", 13):
        assert "_cute_partial_sum_helper" in bound.to_code(config)
    with (
        patch.object(host_partial_sums, "_MAX_CTAS", 12),
        pytest.raises(InvalidConfig, match="not a constant of between 1 and 11 CTAs"),
    ):
        bound.to_code(config)
    # The helpers step past the last column in Int32: the elements stay that
    # far below 2**31.
    assert host_partial_sums._MAX_ELEMENTS == 2**31 - 2**16
    with patch.object(host_partial_sums, "_MAX_ELEMENTS", 481):
        assert "_cute_partial_sum_helper" in bound.to_code(config)
    with (
        patch.object(host_partial_sums, "_MAX_ELEMENTS", 480),
        pytest.raises(InvalidConfig, match="no partial tensor has"),
    ):
        bound.to_code(config)


def test_rows_of_a_dynamic_count_have_no_such_choice() -> None:
    # The lowering needs the count of partial rows as a constant under the
    # config.  With dynamic shapes the input's size sets it, so no config
    # can take the sum and none is offered or seeded.
    kernel = helion.kernel(_block_sums.fn, **(_SETTINGS | {"static_shapes": False}))
    bound = cpu_bind(kernel, (torch.empty(96, 40),))
    assert not bound.config_spec.cute_host_partial_sum_available
    assert all(
        seed.get(_KEY, "off") != "epilogue"
        for seed in bound.config_spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="the epilogue sum requires a sum"):
        bound.to_code(_config(bound, "epilogue"))


def test_a_config_with_more_rows_than_a_sum_takes_is_refused() -> None:
    bound = cpu_bind(_block_sums, (torch.empty(_MAX_ROWS + 8, 16),))
    # The default blocks of 32 rows leave 129 partial rows; blocks of one row
    # leave 4104.
    assert "_cute_partial_sum_helper" in bound.to_code(_epilogue(bound))
    with pytest.raises(InvalidConfig, match=f"between 1 and {_MAX_ROWS} rows"):
        bound.to_code(_epilogue(bound, block_sizes=[1, 1]))


def test_the_norm_backward_examples_take_the_sum() -> None:
    layer = import_example("layer_norm").layer_norm_bwd
    rms = import_example("rms_norm").rms_norm_bwd
    x = torch.empty(64, 40)
    row = torch.empty(64)
    weight = torch.empty(40)
    # (Without a bias gradient the example's host body keeps the bias rows
    # and their sum, in a branch that it does not take.)
    for kernel, arguments, sums, kept in (
        (layer, (x, x, row, row, weight, True), 2, 0),
        (layer, (x, x, row, row, weight, False), 1, 1),
        (rms, (x, x, weight, torch.empty(64, 1)), 1, 0),
    ):
        bound = cpu_bind(kernel, arguments)
        assert bound.config_spec.cute_host_partial_sum_available
        module = ast.parse(bound.to_code(_epilogue(bound)))
        assert len(_calls(_kernel(module), "_cute_partial_column_sum_vector")) == sums
        host = _host(module)
        # The rows come from the workspace, and ``.to(weight.dtype)`` of the
        # FP32 sum is the sum: each binding and each sum is the alternative
        # of a launch that runs as written.
        text = ast.unparse(host)
        # (The flag chooses each output's allocation and each sum.)
        assert text.count(f" if {_KERNEL_SUMS} else ") == 2 * sums
        assert text.count(" is not None else x.new_empty(") == sums
        assert text.count(".sum(0).to(weight.dtype)") == sums + kept
        assert text.count("x.new_empty(") == sums + kept
        assert len(_calls(host, "_cute_partial_sum_empty_like")) == sums
        # The factories allocate from ``x`` and the casts read ``weight``.
        (fetch,) = _calls(host, "_cute_partial_sum_state")
        assert fetch.startswith("_cute_partial_sum_state((x, weight), ((")


@contextmanager
def _filling_uninitialized_memory(fill: bool = True) -> Iterator[None]:
    """Deterministic algorithms that fill uninitialized memory, for the
    block, or with ``fill=False`` neither; the settings are the process's
    again after it."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    filled = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(fill)
    torch.utils.deterministic.fill_uninitialized_memory = fill
    try:
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = filled
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@contextmanager
def _no_state() -> Iterator[None]:
    """The host state's caches, empty for the test."""
    with (
        patch.dict(partial_sums._TICKETS, clear=True),
        patch.dict(partial_sums._STATES, clear=True),
        patch.object(partial_sums, "_state_bytes", 0),
    ):
        yield


def test_the_host_state_is_kept_by_device_stream_and_shapes() -> None:
    like = torch.empty(4)
    with _no_state():
        state = partial_sums.partial_sum_state(like, ((3, 8),), (8,))
        counters, workspace, prototype, kernel_sums = state
        assert isinstance(counters, torch.Tensor)
        assert counters.dtype == torch.int32 and counters.tolist() == [0, 0]
        assert isinstance(workspace, torch.Tensor)
        assert workspace.shape == (3, 8) and workspace.dtype == torch.float32
        assert isinstance(prototype, torch.Tensor)
        assert prototype.shape == (8,) and prototype.dtype == torch.float32
        assert kernel_sums is True
        # The same launch finds the same tensors; another shape has its own
        # rows and the device's one pair of counters.
        assert partial_sums.partial_sum_state(like, ((3, 8),), (8,)) is state
        other = partial_sums.partial_sum_state(like, ((5, 8),), (8, 8))
        assert other[0] is counters and other[1] is not workspace
        shapes = [tuple(tensor.shape) for tensor in other[:-1]]
        assert shapes == [(2,), (5, 8), (8,), (8,)]
        assert partial_sums.partial_sum_ticket(like) is counters
        # Several tensors that the rewrite leaves unread: the first names the
        # device.  A parameter is the tensor it wraps.
        assert partial_sums.partial_sum_state((like, like), (), (8,))[0] is counters
        weight = torch.nn.Parameter(torch.empty(4))
        assert partial_sums.partial_sum_state(weight, ((3, 8),), (8,)) is state
        assert partial_sums.partial_sum_state((like, weight), ((3, 8),), (8,)) is state
        # A state that would pass the byte budget starts the cache over; the
        # counters stay.
        with patch.object(partial_sums, "STATE_CACHE_BYTES", 4 * (3 * 8 + 8)):
            third = partial_sums.partial_sum_state(like, ((2, 8),), (8,))
            assert list(partial_sums._STATES) == [(like.device, None, ((2, 8),), (8,))]
            assert third[0] is counters
            again = partial_sums.partial_sum_state(like, ((3, 8),), (8,))
            assert again is not state and again[0] is counters
            # One that is larger than the budget by itself is not cached: the
            # launch gets tensors of its own, counters included.
            cached = dict(partial_sums._STATES)
            large = partial_sums.partial_sum_state(like, ((3, 8),), (16,))
            assert cached == partial_sums._STATES and large[-1] is True
            assert large[0] is not counters
            assert large[0].tolist() == [0, 0]
            assert partial_sums.partial_sum_state(like, ((3, 8),), (16,)) is not large


def _called(func: object) -> str:
    """A Torch function's name: a method's own, a getter's by its attribute."""
    attribute = getattr(getattr(func, "__self__", None), "__name__", None)
    return attribute or func.__name__  # type: ignore[attr-defined]


class _Passing(torch.overrides.TorchFunctionMode):
    """A function mode that counts the Torch functions it sees."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: Counter[str] = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.seen[_called(func)] += 1
        return func(*args, **(kwargs or {}))


class _Dispatching(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _Logged(torch.Tensor):
    """A tensor that counts the Torch functions it is an argument of."""

    seen: ClassVar[Counter[str]] = Counter()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.seen[_called(func)] += 1
        return super().__torch_function__(func, types, args, kwargs)


def test_the_statements_run_as_written_where_the_rewrite_is_not_the_program() -> None:
    """Under a Torch function or dispatch mode, with a replaced method that
    the rewrite stands for, or for a tensor of a subclass, the launch gets no
    workspace and the host's own sums: counters and prototypes of its own,
    and nothing enters or leaves the caches."""
    like = torch.empty(4)
    request = (((3, 8),), (8,))
    with _no_state():
        cached = partial_sums.partial_sum_state(like, *request)
        states, tickets = dict(partial_sums._STATES), dict(partial_sums._TICKETS)

        def as_written(
            *, like: object = like, seen: Counter[str] | None = None
        ) -> None:
            state = partial_sums.partial_sum_state(like, *request)
            # Neither a function mode nor a tensor of a subclass has seen
            # anything of the call: the device it read and the tensors it
            # allocated are not the program's.
            assert not seen
            counters, workspace, prototype, kernel_sums = state
            assert workspace is None and kernel_sums is False
            assert counters is not cached[0] and prototype is not cached[2]
            # No CTA of the launch is a helper: the kernel does not sum.
            assert counters.tolist() == [partial_sums.NO_HELPERS] * 2
            assert prototype.shape == (8,)
            assert states == partial_sums._STATES
            assert tickets == partial_sums._TICKETS

        with _Passing() as passing:
            as_written(seen=passing.seen)
        with _Dispatching():
            as_written()
        for owner in (torch.Tensor, torch.nn.Parameter):
            for method in ("sum", "to", "new_empty"):
                original = getattr(owner, method)
                with patch.object(
                    owner,
                    method,
                    lambda *args, _f=original, **kwargs: _f(*args, **kwargs),
                ):
                    as_written()
        _Logged.seen.clear()
        logged = like.as_subclass(_Logged)
        for tensors in (logged, (like, logged), (logged, like)):
            as_written(like=tensors, seen=_Logged.seen)
        # A partial tensor that the host bound as written and that is not
        # what the kernel was built for: another dtype (a factory without one
        # after the default changed), shape or strides, an address that is no
        # multiple of a 16-byte vector, a tensor that autograd tracks.
        rows = torch.empty(3, 8)
        built = (((3, 8), (8, 1)),)
        with warnings.catch_warnings():
            # (Torch warns that the layout is in beta.)
            warnings.simplefilter("ignore", UserWarning)
            compressed = torch.ones(3, 8).to_sparse_csr()
        assert partial_sums.partial_sum_state(rows, (), (8,), built)[-1] is True
        assert partial_sums.partial_sum_state((rows, like), (), (8,), built)[-1] is True
        states, tickets = dict(partial_sums._STATES), dict(partial_sums._TICKETS)
        for other in (
            rows.double(),
            torch.empty(3, 12),
            torch.empty(4, 8),
            torch.empty(8, 3).t(),
            torch.empty(3, 16)[:, ::2],
            torch.empty(25)[1:].view(3, 8),
            torch.empty(3, 8, requires_grad=True),
            # A layout without strides or an address, which the check does
            # not ask for.
            compressed,
        ):
            for tensors in (other, (other, like)):
                state = partial_sums.partial_sum_state(tensors, (), (8,), built)
                counters, prototype, kernel_sums = state
                assert kernel_sums is False and prototype.shape == (8,)
                assert counters.tolist() == [partial_sums.NO_HELPERS] * 2
        assert states == partial_sums._STATES and tickets == partial_sums._TICKETS
        # A fake launch (the standalone export runs the host on FakeTensors)
        # gets fake tensors, which no later launch finds.
        with FakeTensorMode() as mode:
            state = partial_sums.partial_sum_state(mode.from_tensor(like), *request)
            assert isinstance(state[0], FakeTensor) and state[-1] is False
        assert states == partial_sums._STATES and tickets == partial_sums._TICKETS
        assert partial_sums.partial_sum_state(like, *request) is cached


def test_a_launch_that_runs_as_written_has_no_helper() -> None:
    """The host code of a launch, with a launcher that records what the
    kernel would be given: the stream's counters and a fresh output, or,
    where the statements run as written, counters that leave the launch
    without helpers, so that the kernel sums nothing whatever the program's
    factory returned."""
    values = torch.randn(96, 40)
    bound = cpu_bind(_block_sums, (values,))
    compiled = bound.compile_config(_epilogue(bound), allow_print=False)
    launches: list[tuple[torch.Tensor, ...]] = []

    def launcher(kernel: object, grid: object, *arguments: object, **_: object) -> None:
        launches.append(
            tuple(value for value in arguments if isinstance(value, torch.Tensor))
        )
        # (No kernel runs: the rows are what a kernel would have stored.)
        partial = launches[-1][2]
        partial[:, : values.size(1)] = 1.0

    class Wider(_Passing):
        """A mode whose ``new_empty`` returns more columns than asked for."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.new_empty:
                return torch.zeros(12, 48)
            return super().__torch_function__(func, types, args, kwargs)

    with _no_state():
        _, sums = compiled(values, _launcher=launcher)
        *_, partial, output, counters = launches[-1]
        assert counters.tolist() == [0, 0]
        assert partial_sums.partial_sum_ticket(values) is counters
        assert sums is output and partial.shape == (12, 40)
        with Wider():
            _, sums = compiled(values, _launcher=launcher)
        *_, partial, output, counters = launches[-1]
        # The program's own tensor and sum; the kernel is given an output
        # that it does not write.
        assert partial.shape == (12, 48) and sums.shape == (48,)
        assert sums.tolist() == [12.0] * 40 + [0.0] * 8
        assert output.shape == (40,) and sums is not output
        assert counters.tolist() == [partial_sums.NO_HELPERS] * 2
        assert partial_sums.partial_sum_ticket(values).tolist() == [0, 0]


def test_filled_uninitialized_memory_runs_the_statements_as_written() -> None:
    """With deterministic algorithms that fill uninitialized memory, a fresh
    tensor shows a row the kernel left out: the factories run, and with them
    the host's sums of what they returned."""
    like = torch.empty(4)
    with _no_state(), _filling_uninitialized_memory(False):
        cached = partial_sums.partial_sum_state(like, ((3, 8),), (8,))
        states = dict(partial_sums._STATES)
        with _filling_uninitialized_memory():
            state = partial_sums.partial_sum_state(like, ((3, 8),), (8,))
        counters, workspace, prototype, kernel_sums = state
        assert workspace is None and kernel_sums is False
        assert counters.tolist() == [partial_sums.NO_HELPERS] * 2
        assert prototype.shape == (8,) and prototype is not cached[2]
        assert states == partial_sums._STATES
        assert partial_sums.partial_sum_state(like, ((3, 8),), (8,)) is cached


def _documented_sum(rows: torch.Tensor) -> torch.Tensor:
    """``rows.sum(0)`` in the order of adds of the device helpers: blocks of
    64 rows, row ``r`` of a block in accumulator ``r % 8`` of eight that are
    combined pairwise, block ``b`` in accumulator ``b % 8`` of eight more."""

    def pairwise(parts: list[np.ndarray]) -> np.ndarray:
        return ((parts[0] + parts[1]) + (parts[2] + parts[3])) + (
            (parts[4] + parts[5]) + (parts[6] + parts[7])
        )

    values = rows.cpu().numpy()
    zero = np.zeros(values.shape[1], dtype=np.float32)
    blocks = [zero] * 8
    for block, start in enumerate(range(0, values.shape[0], 64)):
        parts = [zero] * 8
        for row, value in enumerate(values[start : start + 64]):
            parts[row % 8] = parts[row % 8] + value
        blocks[block % 8] = blocks[block % 8] + pairwise(parts)
    return torch.from_numpy(pairwise(blocks))


# One kernel a case, each for a path of the helpers: a single CTA; fewer CTAs
# than helpers; whole 64-row blocks in pairs, alone and with a ragged last
# block (200 = 128 + 64 + 8); rows of no whole vectors (the scalar sum); the
# most rows a sum takes; and a block of four threads, which keeps a vector's
# accumulators in one thread where the others spread them over eight lanes.
@pytest.mark.parametrize(
    ("rows", "columns", "overrides"),
    [
        (1, 8, {}),
        (3, 40, {}),
        (200, 96, {}),
        (65, 1024, {"num_threads": [16, 8]}),
        (128, 42, {}),
        (_MAX_ROWS, 4, {"block_sizes": [64, 4]}),
        (200, 96, {"num_threads": [1, 4]}),
    ],
)
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_kernel_adds_the_rows_in_the_documented_order(
    rows: int, columns: int, overrides: dict[str, object]
) -> None:
    generator = torch.Generator().manual_seed(rows * 4099 + columns)
    bound = _copy_sum.bind((torch.empty(rows, columns, device=DEVICE),))
    bound.set_config(_epilogue(bound, **overrides))
    for _ in range(3):
        values = torch.randn(rows, columns, generator=generator).to(DEVICE)
        result = bound(values)
        assert torch.equal(result.cpu(), _documented_sum(values))


# A wait of no polls: every helper that is not the launch's last arrival gives
# up at once, and the last arrival sums the chunks of those that gave up
# before it.  The sums and the counters are those of a launch whose helpers
# waited: fewer CTAs than helpers, more CTAs than helpers, the scalar sum.
# (Shapes of their own: a kernel bound for the shapes of the test above keeps
# the wait it was rendered with.)
@pytest.mark.parametrize(
    ("rows", "columns", "overrides"),
    [
        (24, 48, {}),
        (1160, 96, {}),
        (136, 42, {}),
    ],
)
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_last_arrival_sums_for_the_helpers_that_gave_up(
    rows: int, columns: int, overrides: dict[str, object]
) -> None:
    generator = torch.Generator().manual_seed(rows * 4099 + columns)
    with patch.object(host_partial_sums, "_WAIT_POLLS", 0):
        bound = _copy_sum.bind((torch.empty(rows, columns, device=DEVICE),))
        config = _epilogue(bound, **overrides)
        (arrive,) = _calls(
            _kernel(ast.parse(bound.to_code(config))), "_cute_partial_sum_helper"
        )
        assert arrive.endswith(", 0)")
        bound.set_config(config)
        for _ in range(8):
            values = torch.randn(rows, columns, generator=generator).to(DEVICE)
            result = bound(values)
            assert torch.equal(result.cpu(), _documented_sum(values))
        torch.cuda.synchronize()
        assert partial_sums.partial_sum_ticket(values).tolist() == [0, 0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_launches_of_a_stream_share_the_counters_and_leave_them_at_zero() -> None:
    generator = torch.Generator().manual_seed(0)
    one = _block_sums.bind((torch.empty(96, 40, device=DEVICE),))
    two = _two_sums.bind((torch.empty(40, 24, device=DEVICE),))
    for bound in (one, two):
        bound.set_config(_epilogue(bound))

    def check_one() -> None:
        values = torch.randn(96, 40, generator=generator).to(DEVICE)
        doubled, sums = one(values)
        torch.testing.assert_close(doubled, values * 2)
        torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)

    # Two kernels in turn: each launch finds the counters at zero.
    for _ in range(3):
        check_one()
        values = torch.randn(40, 24, generator=generator).to(DEVICE)
        sums, squares = two(values)
        torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
        expected = (values * values).sum(0).to(torch.float16)
        torch.testing.assert_close(squares, expected, rtol=2e-3, atol=2e-3)
    torch.cuda.synchronize()
    counters = partial_sums.partial_sum_ticket(torch.empty(0, device=DEVICE))
    assert counters.tolist() == [0, 0]
    # A launch on another stream has counters and rows of its own.
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):
        other = partial_sums.partial_sum_ticket(torch.empty(0, device=DEVICE))
        check_one()
    stream.synchronize()
    assert other is not counters and other.tolist() == [0, 0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_captured_launch_owns_its_counters_and_rows() -> None:
    generator = torch.Generator().manual_seed(1)
    values = torch.randn(96, 40, generator=generator).to(DEVICE)
    bound = _block_sums.bind((values,))
    bound.set_config(_epilogue(bound))
    bound(values)
    torch.cuda.synchronize()
    states = len(partial_sums._STATES)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, sums = bound(values)
    # The capture allocated its own state, which the graph keeps.
    assert len(partial_sums._STATES) == states
    for _ in range(3):
        values.copy_(torch.randn(96, 40, generator=generator))
        graph.replay()
        torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    # An eager launch after the replays finds its counters at zero.
    _, sums = bound(values)
    torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    torch.cuda.synchronize()
    assert partial_sums.partial_sum_ticket(values).tolist() == [0, 0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_only_a_stream_that_can_capture_is_asked_whether_it_does() -> None:
    """CUDA captures no launch of the default stream, so a launch there does
    not ask (the question is a CUDA call of every launch); a launch of
    another stream asks, and gets tensors of its own while that one
    captures."""
    like = torch.empty(4, device=DEVICE)
    request = (((3, 8),), (8,))
    answers: list[tuple[int, bool]] = []
    capturing = partial_sums.stream_capturing

    def ask(index: int, stream: int) -> bool:
        # (The launch passes the handle that it has read for its key.)
        assert stream == torch.cuda.current_stream(index).cuda_stream
        answers.append((index, capturing(index, stream)))
        return answers[-1][1]

    # The device that is asked is the tensor's.
    no, yes = (like.get_device(), False), (like.get_device(), True)
    with _no_state(), patch.object(partial_sums, "stream_capturing", ask):
        assert torch.cuda.current_stream().cuda_stream == 0
        state = partial_sums.partial_sum_state(like, *request)
        assert partial_sums.partial_sum_state(like, *request) is state
        assert not answers
        with torch.cuda.stream(torch.cuda.Stream(device=DEVICE)):
            other = partial_sums.partial_sum_state(like, *request)
            assert partial_sums.partial_sum_state(like, *request) is other
        assert answers == [no, no] and other is not state
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            captured = partial_sums.partial_sum_state(like, *request)
            assert partial_sums.partial_sum_state(like, *request) is not captured
        assert answers == [no, no, yes, yes]
        assert captured[0] is not state[0] and captured[0] is not other[0]
        assert len(partial_sums._STATES) == 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_per_thread_stream_keeps_a_state_per_thread() -> None:
    """CUDA's per-thread default stream (handle 2) is a queue of its own in
    every host thread, and no order relates the launches of two threads on
    it: each thread keeps a state and counters of its own there
    (``stream_queue``), where two threads on one ordinary stream share
    theirs.  A thread that starts after another has ended is not handed what
    the ended thread kept."""
    like = torch.empty(4, device=DEVICE)
    request = (((3, 8),), (8,))

    def take(stream: torch.cuda.Stream) -> tuple[object, ...]:
        with torch.cuda.stream(stream):
            state = partial_sums.partial_sum_state(like, *request)
            return state, state[0], partial_sums.partial_sum_ticket(like)

    per_thread = torch.cuda.ExternalStream(2, device=like.device)
    shared = torch.cuda.Stream(device=like.device)
    with _no_state():
        try:
            # One worker thread, alive beside this one while both take theirs.
            with ThreadPoolExecutor(max_workers=1) as worker:
                mine = take(per_thread)
                theirs = worker.submit(take, per_thread).result()
                mine_again = take(per_thread)
                theirs_again = worker.submit(take, per_thread).result()
                on_shared = take(shared)
                their_shared = worker.submit(take, shared).result()
            assert len(partial_sums._STATES) == 3
            assert len(partial_sums._TICKETS) == 3
            # The worker has ended: the next thread often gets its identifier.
            with ThreadPoolExecutor(max_workers=1) as successor:
                later = successor.submit(take, per_thread).result()
            assert len(partial_sums._STATES) == 4
            assert len(partial_sums._TICKETS) == 4
        finally:
            # The counters' fills are queued on each thread's stream: the
            # device is done with them before the caches drop the tensors.
            torch.cuda.synchronize(like.device)
    for mine_, theirs_, mine_again_, theirs_again_, on_shared_, their_shared_ in zip(
        mine, theirs, mine_again, theirs_again, on_shared, their_shared, strict=True
    ):
        assert mine_ is not theirs_
        assert mine_again_ is mine_ and theirs_again_ is theirs_
        assert their_shared_ is on_shared_ is not mine_
    for later_, mine_, theirs_ in zip(later, mine, theirs, strict=True):
        assert later_ is not theirs_ and later_ is not mine_
    # A state's counters are its queue's.
    assert mine[1] is mine[2] and theirs[1] is theirs[2]


class _DoubledSum(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        return result * 2 if func is torch.Tensor.sum else result


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_launch_runs_as_written_where_the_rewrite_is_not_the_program() -> None:
    generator = torch.Generator().manual_seed(3)
    values = torch.randn(96, 40, generator=generator).to(DEVICE)
    bound = _block_sums.bind((values,))
    bound.set_config(_epilogue(bound))
    _, sums = bound(values)
    torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    # A mode that replaces ``Tensor.sum`` sees the host's call, as it does
    # without the rewrite.
    with _DoubledSum():
        _, doubled = bound(values)
    torch.testing.assert_close(doubled, 2 * values.sum(0), rtol=1e-5, atol=1e-5)
    # The kernel of such a launch sums nothing: its 12 CTAs count themselves
    # from below zero, none is a helper, and the output it was given keeps
    # what the launcher here put there.
    compiled = bound.compile_config(_epilogue(bound), allow_print=False)
    given: list[tuple[torch.Tensor, torch.Tensor]] = []

    def launcher(kernel: object, grid: object, *arguments: object, **options: object):
        *_, output, counters = (
            value for value in arguments if isinstance(value, torch.Tensor)
        )
        output.fill_(-7.0)
        given.append((output, counters))
        return default_cute_launcher(kernel, grid, *arguments, **options)

    with _Passing():
        _, sums = compiled(values, _launcher=launcher)
    torch.cuda.synchronize()
    output, counters = given[-1]
    torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    assert output.tolist() == [-7.0] * 40
    assert counters.tolist() == [partial_sums.NO_HELPERS + 12, partial_sums.NO_HELPERS]
    # The same launcher under no mode: the kernel writes the output, which
    # the host returns, and the stream's counters are zero again.
    _, sums = compiled(values, _launcher=launcher)
    torch.cuda.synchronize()
    output, counters = given[-1]
    assert sums is output and counters.tolist() == [0, 0]
    torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    # With uninitialized memory filled, the rows are the binding's own tensor
    # and the sum the host's.
    with _filling_uninitialized_memory():
        _, filled = bound(values)
    torch.testing.assert_close(filled, values.sum(0), rtol=1e-5, atol=1e-5)
    _, sums = bound(values)
    torch.testing.assert_close(sums, values.sum(0), rtol=1e-5, atol=1e-5)
    torch.cuda.synchronize()
    assert partial_sums.partial_sum_ticket(values).tolist() == [0, 0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_standalone_export_is_refused_and_caches_nothing() -> None:
    """The export runs the host on FakeTensors to capture its launches: the
    state that launch fetches is fake and its own, and the per-stream state
    is not something a standalone module carries."""
    values = torch.empty(96, 40, device=DEVICE)
    bound = _block_sums.bind((values,))
    with (
        _no_state(),
        pytest.raises(NotImplementedError, match="helion.runtime.cute.partial_sums"),
    ):
        try:
            bound.to_code(
                _epilogue(bound),
                options=helion.OutputCodeOptions(allow_helion_deps=False),
            )
        finally:
            assert not partial_sums._STATES and not partial_sums._TICKETS


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_layer_norm_backward_matches_its_host_sums() -> None:
    """The example's sums under the kernel's tail against the host's, and
    what the tensors that the rewrite leaves unread decide: the casts read
    ``weight.dtype``, which the kernel's output stands for."""
    kernel = import_example("layer_norm").layer_norm_bwd
    generator = torch.Generator().manual_seed(2)

    def arguments() -> tuple[object, ...]:
        x = torch.randn(256, 96, generator=generator).to(DEVICE)
        grad = torch.randn(256, 96, generator=generator).to(DEVICE)
        mean = x.mean(-1)
        rstd = torch.rsqrt(x.var(-1, correction=0) + 1e-5)
        return (
            grad,
            x,
            mean,
            rstd,
            torch.randn(96, generator=generator).to(DEVICE),
            True,
        )

    first = arguments()
    *tensors, weight, bias = first
    results = {}
    seen = {}
    for layout in ("off", "epilogue"):
        bound = kernel.bind(first)
        bound.set_config(_config(bound, layout))
        with _no_state():
            # A parameter is the tensor it wraps: the kernel's sums, from the
            # stream's state.
            parameter = bound(*tensors, torch.nn.Parameter(weight), bias)
            states = len(partial_sums._STATES)
            assert states == (layout == "epilogue")
            # Tensors of a subclass see the calls of the program and no
            # others: the statements run as written, on tensors of the
            # launch's own.  (``x`` allocates the rows and the casts read
            # ``weight.dtype``.)
            grad, x, *rest = tensors
            _Logged.seen.clear()
            logged = bound(
                grad, x.as_subclass(_Logged), *rest, weight.as_subclass(_Logged), bias
            )
            seen[layout] = dict(_Logged.seen)
            assert len(partial_sums._STATES) == states
            results[layout] = bound(*first)
            assert len(partial_sums._STATES) == states
            for other in (parameter, logged):
                for value, expected in zip(other, results[layout], strict=True):
                    torch.testing.assert_close(
                        value.as_subclass(torch.Tensor), expected, rtol=1e-5, atol=1e-5
                    )
    for off, epilogue in zip(results["off"], results["epilogue"], strict=True):
        torch.testing.assert_close(epilogue, off, rtol=1e-5, atol=1e-5)
    # The program's two factories, two sums and their two casts among them.
    assert all(seen["off"][name] == 2 for name in ("new_empty", "sum", "to"))
    assert seen["epilogue"] == seen["off"]
