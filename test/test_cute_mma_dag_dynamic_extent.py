"""The register-MMA DAG over a root axis of runtime extent (``static_shapes=False``).

A dynamic-shape kernel whose only runtime size is a root tile axis's extent (an
int8 linear's M, every other dim and every stride specialized) matches the
warp path: the axis is ``Axis.dynamic``, every CTA tile may be the partial last
one and is predicated against the runtime size, and one binding serves every M
of an alignment class (the seeds rank tiles at the first binding's size hint;
the rendered program reads the runtime size).  The schedules that count work
items from the extents (tensor memory, persistent launches) refuse it, and a
runtime size on any other axis, or a stride no binding fact keeps, keeps the
program off the lowering.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compiler.cute.cute_mma_dag import mma_dag_config_reason
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_int8_kernels import nibble_linear
from helion._testing.cute_int8_kernels import nibble_linear_fixed_layout
from helion._testing.cute_int8_kernels import nibble_operands
from helion._testing.cute_int8_kernels import nibble_reference
from helion._testing.cute_sm120 import sm120_render_target
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("the DAG lowering needs the compiled path"),
]

pytest.importorskip("cutlass")


def _kernel(fn, **settings):
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
        **settings,
    )


def _cpu_operands(m: int, n: int = 384, k: int = 1024):
    return (
        torch.empty(m, k, dtype=torch.int8),
        torch.empty(n, k // 2, dtype=torch.uint8),
        torch.empty(n, k // 256, dtype=torch.float16),
    )


def int8_rows(a: torch.Tensor, b: torch.Tensor, keyed: hl.constexpr) -> torch.Tensor:
    """An int8 GEMM whose sizes but M are specialized, and its strides too
    when ``keyed``: otherwise a contiguous input's traced strides are
    literals of the first call that no binding fact keeps without exact
    input metadata."""
    m = a.size(0)
    k = hl.specialize(a.size(1))
    n = hl.specialize(b.size(0))
    if keyed:
        hl.specialize(a.stride(0))
        hl.specialize(a.stride(1))
        hl.specialize(b.stride(0))
        hl.specialize(b.stride(1))
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k, block_size=128):
            acc = hl.dot(a[tile_m, tile_k], b[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.float32)
    return out


def _size_symbols(bound, tensor_index: int = 0) -> set[object]:
    """The symbols of the first input's M, read before anything renders
    (``_sympy_`` applies the replacements installed since)."""
    size = bound.fake_args[tensor_index].size(0)
    assert isinstance(size, torch.SymInt)
    return set(size._sympy_().free_symbols)


@pytest.mark.cpu_only
class TestDynamicExtentRenders(TestCase):
    def test_runtime_m_is_a_dynamic_ragged_root_axis(self) -> None:
        with sm120_render_target():
            bound = _kernel(nibble_linear_fixed_layout)._bind_isolated(
                _cpu_operands(300)
            )
            symbols = _size_symbols(bound)
            with bound.env:
                facts = bound.config_spec.cute_mma_dag_facts
                default = bound.config_spec.default_config()
            assert facts is not None
            roots = [axis for axis in facts.axes if axis.kind == "root"]
            # M: runtime (its extent the size hint), every tile possibly
            # partial; N: the specialized 384.
            assert [(a.dynamic, a.ragged) for a in roots] == [
                (True, True),
                (False, False),
            ]
            assert roots[0].extent == 300 and roots[1].extent == 384
            # The int8 default is the warp path at the runtime extent too,
            # its operand tiles fetched by tensor maps (the codes view reads
            # its input's bound alignment residue).
            assert default.config["cute_mma_dag"] == "warp"
            code = bound.to_code(default)
            # Rendering read no size as an int: the binding holds no
            # replacement for M (one would key every M apart).
            assert not (symbols & set(bound.env.shape_env.replacements))
        assert "md_tma" in code and "ldg_s8" not in code
        signature = re.search(r"@cute\.kernel\ndef \w+\(([^)]*)\)", code)
        assert signature is not None
        names = [p.strip().split(":")[0] for p in signature.group(1).split(",")]
        # The kernel takes M as an argument and predicates the rows against it.
        m = next(n for n in names if n in ("m", "codes_size_0"))
        assert re.search(rf"\+ md_\w+ < {m}\b", code), code
        assert "< 300" not in code

    def test_runtime_extent_refuses_extent_counting_schedules(self) -> None:
        with sm120_render_target():
            bound = _kernel(nibble_linear_fixed_layout)._bind_isolated(
                _cpu_operands(300)
            )
            with bound.env:
                facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None
        sizes = {axis.block_id: 64 for axis in facts.axes if axis.tunable}
        reason = mma_dag_config_reason(facts, sizes, 4, 1, persistent=True)
        assert reason == "a runtime extent runs only on the warp path's flat grid"
        assert mma_dag_config_reason(facts, sizes, 4, 1) is None

    def test_a_runtime_extent_off_the_root_axes_declines(self) -> None:
        # ``nibble_linear`` leaves N and the layouts runtime: the DAG keeps
        # its static-extent contract and declines.
        with sm120_render_target():
            bound = _kernel(nibble_linear)._bind_isolated(_cpu_operands(300))
            with bound.env:
                assert bound.config_spec.cute_mma_dag_facts is None

    def test_unkeyed_strides_decline(self) -> None:
        # The traced strides of unspecialized contiguous inputs are
        # literals of the first call; without exact input metadata in the
        # key a later call at other strides would reuse the program.  With
        # the strides specialized the same GEMM matches.
        a = torch.empty(300, 512, dtype=torch.int8)
        b = torch.empty(256, 512, dtype=torch.int8)
        with sm120_render_target():
            for keyed in (False, True):
                bound = _kernel(int8_rows)._bind_isolated((a, b, keyed))
                with bound.env:
                    facts = bound.config_spec.cute_mma_dag_facts
                assert (facts is not None) == keyed

    def test_one_binding_serves_runtime_extents(self) -> None:
        # The DAG keys no input metadata for a runtime extent: two calls at
        # sizes of one residue class (the bound residues, modulo the widest
        # packet's 32 int8 lanes, key the rest) share the binding.
        kernel = _kernel(nibble_linear_fixed_layout)
        with sm120_render_target():
            first = kernel.bind(_cpu_operands(300))
            second = kernel.bind(_cpu_operands(332))
            assert first is second
            assert (
                "input_tensor_metadata"
                not in first.env.compiler_fact_specialization_facts
            )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_one_compiled_kernel_runs_every_runtime_m() -> None:
    """One dynamic-shape kernel, compiled once, over row counts of one
    alignment class (modulo 32): a lone partial tile, then one, two and four
    full tiles before a partial one, with the codes fetched by tensor maps --
    exact against the reference (``nibble_reference`` sums in the kernel's
    order)."""
    kernel = _kernel(
        nibble_linear_fixed_layout,
        config=helion.Config(
            block_sizes=[64, 128],
            cute_mma_dag="warp",
            cute_mma_dag_warps=4,
            cute_mma_dag_stages=2,
            cute_mma_dag_loads="tma",
        ),
    )
    symbols: set[object] = set()
    for m in (5, 37, 69, 133, 261):
        args = nibble_operands(m, 384, 1024, device=DEVICE)
        if not symbols:
            symbols = _size_symbols(kernel.bind(args))
        torch.testing.assert_close(
            kernel(*args).cpu(), nibble_reference(*args), rtol=0, atol=0
        )
    assert len(kernel._bound_kernels) == 1
    (bound,) = kernel._bound_kernels.values()
    assert len(bound._compile_cache) == 1
    assert not (symbols & set(bound.env.shape_env.replacements))
