from __future__ import annotations

import ast
import dataclasses
import functools
import itertools
from itertools import pairwise
import math
import operator
from pathlib import Path
import re
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _hardware
from helion._compiler._inductor.template_buffer import render_inductor_ast
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute import cute_mma
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute import ragged_k_gemm_codegen
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.packet_flush_names import streaming_store_rendered
from helion._compiler.cute.ragged_k_gemm import RaggedKGemmSchedule
from helion._compiler.cute.ragged_k_gemm import analyze_ragged_k_gemm
from helion._compiler.cute.ragged_k_gemm import max_ragged_k_stages
from helion._compiler.cute.ragged_k_gemm import ragged_k_smem_bytes
from helion._compiler.cute.ragged_k_gemm import window_can_cut_a_row
from helion._compiler.cute.ragged_k_gemm_codegen import RAGGED_K_PLAN_KEY
from helion._compiler.cute.ragged_k_gemm_codegen import rewrite_plans
from helion._compiler.cute.ragged_k_gemm_codegen import rewrite_rowless_tiles
from helion._compiler.cute.ragged_k_gemm_codegen import without_row_window
from helion._compiler.cute.ragged_k_gemm_config import RAGGED_K_CONFIG_KEYS
from helion._compiler.cute.ragged_k_gemm_config import STAGES_SHORT
from helion._compiler.cute.ragged_k_gemm_config import ragged_k_facts_of
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.tcgen05 import search_plan
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import cute_epilogue
from helion._testing import cute_offline
from helion._testing import default_cute_mma_support
from helion._testing import far_tensors
from helion._testing.cuda_page_touch import UVM_BLOCK_BYTES
from helion._testing.cuda_page_touch import tensor_at_block_end
from helion._testing.cute_codegen import HostStorage
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.aot_cache import ShapeKey
from helion.autotuner.aot_cache import TunedConfig
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.pattern_search import PatternSearch
from helion.exc import BackendUnsupported
from helion.exc import InputTensorNumelExceedsIndexType
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute import sass_check
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_dynamic_ab_tensormaps

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from types import CodeType
    from typing_extensions import Self

    from helion._compiler.cute.ragged_k_gemm import RaggedKGemmProof
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# The B200 model with tcgen05 MMA support and a device's own facts: the SM
# count as its matmul planners read it, the tcgen05 budget a device derives
# from its capacity (the capacity less the AB reserve) and the reduction
# budget a device reports, its opt-in capacity. Every test but the device
# ones binds and renders on it.
_DEVICE_FACTS: dict[str, int] = {"reduction_smem_budget_bytes": 232448}
cpu_render = pytest.mark.cpu_render(
    mma_support=default_cute_mma_support(), matmul_num_sm=B200.num_sm, **_DEVICE_FACTS
)


def _gb300() -> AbstractContextManager[None]:
    """The GB300 model with the same support and a device's own facts. A
    bind inside it is a GB300's, inside the module's B200 model as outside
    it: every fact the outer model sets is set here
    (``test_each_device_model_binds_and_renders_on_its_own_facts``)."""
    return cpu_render_target(
        GB300,
        mma_support=default_cute_mma_support(),
        matmul_num_sm=GB300.num_sm,
        **_DEVICE_FACTS,
    )


ROWS, GROUPS, M, N = 96, 3, 512, 256


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[g] = lhs[rows_g].T @ rhs[rows_g]``: the natural source."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _spelled_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The natural source with every tile of a subscript spelled as its
    ``.index``."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm.index].T, rhs[row, tn.index])
        out[g.begin, tm.index, tn.index] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _masked_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The natural source with the row tile's bound spelled out as a mask on
    both loads: ``hl.load`` then checks every element against its matrix."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            live = (r.index < count)[:, None]
            left = hl.load(lhs, [row, tm], extra_mask=live)
            right = hl.load(rhs, [row, tn], extra_mask=live)
            acc = torch.addmm(acc, left.T, right)
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _scaled_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = (acc * 2.0).to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _shifted_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index + 1
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _late_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The natural source over a grid whose second axis begins at 256: an
    axis of the output's extent that writes none of its first 256 rows."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([0, 256, 0], [groups, m + 256, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _seeded_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.full([tm, tn], 1.0, dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _printed_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The natural source with a device print beside the contraction."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        hl.device_print("start ", start)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _window_row_contraction(
    lhs: torch.Tensor,
    buffer: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The right operand's rows live in a flat buffer, from a byte position
    read on device (kept on a 16-byte boundary)."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = (position[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            right = buffer[base + row[:, None] * n + tn.index[None, :]]
            acc = torch.addmm(acc, lhs[row, tm].T, right)
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _whole_row_window_contraction(
    lhs: torch.Tensor,
    buffer: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``_window_row_contraction`` with the buffer's position counted in
    rows: no position puts a row across the buffer's edge."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[0] * n
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            right = buffer[base + row[:, None] * n + tn.index[None, :]]
            acc = torch.addmm(acc, lhs[row, tm].T, right)
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


LEFT_PITCH = M + 8


def _aot_cache(bound: BoundKernel, mode: str) -> AOTAutotuneCache:
    """An AOT cache of ``bound`` as far as the choice of a collected config
    for it goes."""
    cache = object.__new__(AOTAutotuneCache)
    cache.mode = mode
    cache.kernel = bound
    cache.autotuner = SimpleNamespace(config_spec=bound.config_spec)
    return cache


def _aot_measured(bound: BoundKernel, configs: list[helion.Config]) -> list[object]:
    """The configs of tuning data that AOT's measure mode times on ``bound``
    (the benchmark is a stub)."""
    timed: list[object] = []

    def benchmark(config: helion.Config) -> SimpleNamespace:
        timed.append(config)
        return SimpleNamespace(perf=1.0)

    cache = _aot_cache(bound, "measure")
    cache.autotuner = SimpleNamespace(
        args=(),
        config_spec=bound.config_spec,
        settings=SimpleNamespace(autotune_precompile=None, autotune_config_filter=None),
        benchmark_provider=SimpleNamespace(setup=lambda: None, cleanup=lambda: None),
        benchmark=benchmark,
        _prepare=lambda: None,
    )
    cache.shape_key = ShapeKey(bound.kernel.name, (), "cpu")
    cache._policy = SimpleNamespace(measurement="", replay_filter=False)
    with (
        patch.object(cache, "_get_all_configs_for_kernel", return_value=configs),
        patch.object(cache, "_extract_shape_features", return_value={}),
        patch.object(cache, "_save_measurement"),
    ):
        assert len(cache._measure_all_configs()) == len(timed)
    return timed


def _aot_exports(
    bound: BoundKernel, args: tuple[object, ...], config: helion.Config
) -> list[object]:
    """The configs that AOT's two export entry points hand to the kernel's
    code generation where the tuning data selects ``config``: a slot of a
    dynamic export, then the static export of the call ``args`` (cut off
    behind the config: no code is generated and no file written)."""
    reached: list[object] = []

    def unsearched(
        self: BoundKernel, config: helion.Config, report: bool = False
    ) -> helion.Config:
        reached.append(config)
        return config

    class Reached(Exception):
        pass

    cache = _aot_cache(bound, "compile")
    cache.args = args
    with patch.object(type(bound), "_unsearched_config", unsearched):
        cache._selected_config(dict(config), None)
        with (
            patch.object(cache, "_get_heuristic_config", return_value=config),
            patch.object(cache, "_bundle_config", side_effect=lambda config: config),
            patch.object(
                type(bound), "_unsearched_overrides_identity", side_effect=Reached
            ),
            pytest.raises(Reached),
        ):
            cache._compile_current_static_shape(
                Path("heuristic"), bound.kernel.name, model_source=b""
            )
    assert len(reached) == 2
    return reached


def _aot_collect_hit(bound: BoundKernel, config: helion.Config) -> object:
    """What AOT's collect mode returns for a binding whose exact shape the
    tuning data holds with ``config`` (None: the shape is tuned)."""
    cache = _aot_cache(bound, "collect")
    cache.shape_key = SimpleNamespace(stable_hash=lambda: "0" * 8)
    cache._tuned_configs = {
        bound.kernel.name: [TunedConfig(config=config, shape_key=cache.shape_key)]
    }
    with patch.object(AOTAutotuneCache, "_can_reuse", return_value=True):
        return cache.get()


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _left_window_contraction(
    left: torch.Tensor,
    rhs: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The left operand's rows live in a flat buffer: padded rows at a
    position counted in 16-byte units."""
    groups, m, n = out.shape
    pitch = m + 8
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[1] * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            a = left[base + row[:, None] * pitch + tm.index[None, :]]
            acc = torch.addmm(acc, a.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _masked_window_contraction(
    left: torch.Tensor,
    rhs: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``_left_window_contraction`` with the buffer read by a masked load,
    which checks every element against the buffer's bounds."""
    groups, m, n = out.shape
    pitch = m + 8
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[1] * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            live = (r.index < count)[:, None]
            a = hl.load(
                left,
                [base + row[:, None] * pitch + tm.index[None, :]],
                extra_mask=live,
            )
            acc = torch.addmm(acc, a.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _start_masked_row_contraction(
    lhs: torch.Tensor, rhs: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The natural source with a mask on the left load that is a value the
    source computes anyway, the group's first row: the program has no
    statement beside the natural source's. The mask is an integer, which
    the readers of a mask do not read alike (``KNOWN_GAPS.md``,
    non-boolean-extra-mask); the test that binds this kernel runs it nowhere."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            left = hl.load(lhs, [row, tm], extra_mask=start)
            acc = torch.addmm(acc, left.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _start_masked_window_contraction(
    left: torch.Tensor,
    rhs: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``_left_window_contraction`` with the same mask on the buffer's load."""
    groups, m, n = out.shape
    pitch = m + 8
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[1] * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            a = hl.load(
                left,
                [base + row[:, None] * pitch + tm.index[None, :]],
                extra_mask=start,
            )
            acc = torch.addmm(acc, a.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _far_rows_contraction(
    left: torch.Tensor,
    rhs: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The left operand's rows lie 2**26 elements apart: the rows of the
    right matrix span more elements than 32 bits count."""
    groups, m, n = out.shape
    pitch = 1 << 26
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[1] * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            a = left[base + row[:, None] * pitch + tm.index[None, :]]
            acc = torch.addmm(acc, a.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _wide_rows_contraction(
    left: torch.Tensor,
    rhs: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The left operand's rows lie twice their features apart: the padding
    behind a row is as wide as the row."""
    groups, m, n = out.shape
    pitch = 2 * m
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[1] * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            a = left[base + row[:, None] * pitch + tm.index[None, :]]
            acc = torch.addmm(acc, a.T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _two_window_contraction(
    left: torch.Tensor,
    right: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Both operands are windows: the lowering takes one at most."""
    groups, m, n = out.shape
    pitch = m + 8
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        left_base = position[1] * 8
        right_base = (position[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            a = left[left_base + row[:, None] * pitch + tm.index[None, :]]
            b = right[right_base + row[:, None] * n + tn.index[None, :]]
            acc = torch.addmm(acc, a.T, b)
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _bounded_row_contraction(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    offsets: torch.Tensor,
    bound: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The natural source over the output rows below a bound read on the
    device: that grid axis has no static size."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    end = bound[0]
    for g, tm, tn in hl.tile([groups, end, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, tm].T, rhs[row, tn])
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _element_window_contraction(
    lhs: torch.Tensor,
    buffer: torch.Tensor,
    position: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A position counted in elements is not known to be a TensorMap base."""
    groups, m, n = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = position[0] // 2
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            right = buffer[base + row[:, None] * n + tn.index[None, :]]
            acc = torch.addmm(acc, lhs[row, tm].T, right)
        out[g.begin, tm, tn] = acc.to(out.dtype)
    return out


def _args(
    *,
    rows: int = ROWS,
    m: int = M,
    n: int = N,
    groups: int = GROUPS,
    dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype | None = None,
    offsets_dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((rows, m), dtype=dtype),
        torch.empty((rows, n), dtype=dtype),
        torch.zeros(groups + 1, dtype=offsets_dtype),
        torch.empty((groups, m, n), dtype=out_dtype or dtype),
    )


# The right operand's buffer holds fewer rows than the left matrix: the
# rows past them are zeros beside the matrix's.
BUFFER_ROWS = ROWS - 16
# The left operand's buffer holds the right matrix's rows only without the
# last row's padding, and is not a whole number of 16-byte units.
LEFT_ELEMENTS = (ROWS - 1) * LEFT_PITCH + M + 3


def _window_args(
    *,
    elements: int = BUFFER_ROWS * N,
    position_dtype: torch.dtype = torch.int64,
    groups: int = GROUPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lhs, _rhs, offsets, out = _args(groups=groups)
    return (
        lhs,
        torch.empty(elements, dtype=lhs.dtype),
        torch.zeros(1, dtype=position_dtype),
        offsets,
        out,
    )


def _left_window_args(*, elements: int = LEFT_ELEMENTS) -> tuple[torch.Tensor, ...]:
    _lhs, rhs, offsets, out = _args()
    left = torch.empty(elements, dtype=rhs.dtype)
    return left, rhs, torch.zeros(2, dtype=torch.int32), offsets, out


def _bind(kernel: Kernel[Any], args: tuple[object, ...]) -> BoundKernel:
    return kernel._bind_isolated(args)


def _config(**overrides: object) -> helion.Config:
    return helion.Config.from_dict(
        {"block_sizes": [256, 256, 64], "cute_ragged_k_gemm": True} | overrides
    )


def _proof(bound: BoundKernel):
    assert bound.host_function is not None
    with bound.env, bound.host_function:
        return analyze_ragged_k_gemm(bound.env, bound.host_function.device_ir)


def _embedded_sources(code: str) -> list[str]:
    return [
        node.value.args[0].value
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "PyCodeCache.load"
        and isinstance(node.value.args[0], ast.Constant)
        and isinstance(node.value.args[0].value, str)
    ]


@functools.cache
def _rendered() -> tuple[str, str, dict[str, object]]:
    """The generated host module of the natural source, its one embedded
    kernel module and the packed template's grouped plan as the grouped
    lowering hands it to ``rewrite_plans``, rendered once for the tests that
    read them."""
    template_plans: list[list[dict[str, object]]] = []

    def recorded(
        plans: list[dict[str, object]],
        proof: RaggedKGemmProof,
        schedule: RaggedKGemmSchedule,
    ) -> list[dict[str, object]]:
        template_plans.append([dict(plan) for plan in plans])
        return rewrite_plans(plans, proof, schedule)

    with patch.object(ragged_k_gemm_codegen, "rewrite_plans", recorded):
        code = _bind(_row_contraction, _args()).to_code(_config())
    (template,) = template_plans
    template_grouped, _operands, _store = (
        plan for plan in template if plan["kind"] != "helion_mma_dag_alias"
    )
    (native,) = _embedded_sources(code)
    return code, native, template_grouped


@functools.cache
def _rendered_gb300() -> tuple[BoundKernel, object, str]:
    """The natural source bound under the GB300 model, that model's facts as
    the bind had them before it was rendered (``_model_facts``) and its
    generated host module: bound and rendered once for the tests that read
    them."""
    with _gb300():
        bound = _bind(_row_contraction, _args())
        facts = _model_facts(bound)
        return bound, facts, bound.to_code(_config())


@functools.cache
def _rendered_windows(*, left: bool) -> tuple[str, str]:
    """The same for the flat-buffer forms."""
    if left:
        code = _bind(_left_window_contraction, _left_window_args()).to_code(_config())
    else:
        code = _bind(_window_row_contraction, _window_args()).to_code(_config())
    (native,) = _embedded_sources(code)
    return code, native


@functools.cache
def _rendered_small_output() -> tuple[str, str]:
    """The packed template as the grouped lowering renders it and the kernel
    module made from it, for an output whose rows over all groups hold fewer
    elements in the template than the device's fetch window: 3 groups of 256
    rows are 49,152 BF16 elements at the template's 64 a row, under the
    window's 65,536. Rendered once for the tests that read them."""
    templates: list[str] = []

    def recorded(source: str) -> str:
        templates.append(source)
        return without_row_window(source)

    with patch.object(ragged_k_gemm_codegen, "without_row_window", recorded):
        code = _bind(_row_contraction, _args(m=256, n=768)).to_code(_config())
    (template,) = templates
    (native,) = _embedded_sources(code)
    return template, native


@functools.cache
def _rendered_depth(stages: int) -> str:
    """The kernel module of the natural source at another pipeline depth."""
    code = _bind(_row_contraction, _args()).to_code(
        _config(cute_ragged_k_stages=stages)
    )
    (native,) = _embedded_sources(code)
    return native


@functools.cache
def _rendered_ordinary() -> str:
    """The ordinary lowering of the natural source: its default config."""
    bound = _bind(_row_contraction, _args())
    return bound.to_code(bound.config_spec.default_config())


@functools.cache
def _rendered_offsets32() -> str:
    """The kernel module of the natural source over 32-bit offsets."""
    bound = _bind(_row_contraction, _args(offsets_dtype=torch.int32))
    (native,) = _embedded_sources(bound.to_code(_config()))
    return native


@functools.cache
def _rendered_index64() -> str:
    """The kernel module of the natural source under a 64-bit index type."""
    kernel = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    (native,) = _embedded_sources(_bind(kernel, _args()).to_code(_config()))
    return native


class _Strided:
    """A matrix as the launcher reads one, with another row stride (a view
    that wide needs gigabytes of storage)."""

    def __init__(self, tensor: torch.Tensor, row_stride: int) -> None:
        self._tensor, self._row_stride = tensor, row_stride

    def stride(self, dim: int | None = None) -> int | tuple[int, ...]:
        strides = (self._row_stride, 1)
        return strides if dim is None else strides[dim]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tensor, name)


class _Field:
    """The position vector of a window's statements: ``(iterator + index *
    stride).load()`` is its element ``index``."""

    def __init__(self, values: tuple[int, ...], index: int = 0) -> None:
        self.values, self.index = values, index

    def __add__(self, offset: int) -> _Field:
        return _Field(self.values, self.index + offset)

    def load(self) -> int:
        return self.values[self.index]


def _wrapped(value: int) -> int:
    """``value`` as a signed 32-bit integer holds it."""
    return (value + (1 << 31)) % (1 << 32) - (1 << 31)


class _Int64(int):
    """A 64-bit value of the kernel's statements: its sums, differences,
    products and quotients wrap at 64 bits, as the device's do."""

    def __new__(cls, value: int) -> Self:
        return super().__new__(cls, (int(value) + (1 << 63)) % (1 << 64) - (1 << 63))

    def __add__(self, other: int) -> int:
        return _Int64(int(self) + int(other))

    __radd__ = __add__

    def __sub__(self, other: int) -> int:
        return _Int64(int(self) - int(other))

    def __rsub__(self, other: int) -> int:
        return _Int64(int(other) - int(self))

    def __mul__(self, other: int) -> int:
        return _Int64(int(self) * int(other))

    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> int:
        return _Int64(int(self) // int(other))


class _Int32(int):
    """A 32-bit value of the kernel's statements. Its sums, differences,
    products and quotients with another 32-bit value wrap as the device's
    do; with a 64-bit value they are 64-bit, as the DSL promotes them, and
    so are its comparisons."""

    def __new__(cls, value: int) -> Self:
        return super().__new__(cls, _wrapped(int(value)))

    def _with(self, other: int, operation: Callable[[int, int], int]) -> int:
        value = operation(int(self), int(other))
        return _Int32(value) if isinstance(other, _Int32) else _Int64(value)

    def __add__(self, other: int) -> int:
        return self._with(other, operator.add)

    __radd__ = __add__

    def __sub__(self, other: int) -> int:
        return self._with(other, operator.sub)

    def __rsub__(self, other: int) -> int:
        return _Int64(int(other) - int(self))

    def __mul__(self, other: int) -> int:
        return self._with(other, operator.mul)

    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> int:
        return self._with(other, operator.floordiv)


def _integers(position: tuple[int, ...] = ()) -> dict[str, Any]:
    """The names a kernel's integer statements read, to run them on integers
    (Python's ``//`` rounds toward negative infinity, as the DSL's signed
    ``//`` does; what the statements compute wraps at its width, 32 bits or
    64). ``position``:
    the vector a flat buffer's position is loaded from."""
    field = SimpleNamespace(
        iterator=_Field(position), layout=SimpleNamespace(stride=(1,))
    )
    return {
        "cutlass": SimpleNamespace(Int32=_Int32, Int64=_Int64, Boolean=bool),
        "ragged_k_a_field": field,
        "ragged_k_weight_field": field,
    }


def _statements(native: str, indent: int, names: tuple[str, ...]) -> list[str]:
    """The kernel's assignments to names of one of the prefixes ``names``, at
    one indentation: 4 columns once per CTA, 8 in the loop of the group
    metadata, 12 for every tile of the TMA warp."""
    head = " " * indent
    return [
        line.strip()
        for line in native.splitlines()
        if line.startswith(head)
        and not line.startswith(head + " ")
        and line.strip().startswith(names)
    ]


# What a kernel computes once per CTA. For each operand (the template's ``a``
# is the left one, ``weight`` the right), its grid of rows: the operand's rows
# in front of the source's row 0 (below zero where row 0 lies in front of the
# operand), the element its descriptors start at, the rows it holds whole from
# there, and the first as a tile's coordinate takes it; a flat buffer's from
# the base the source computes (``origin``), a matrix's constants. And the rows
# some operand holds, ``[low, high)``.
_GRID = ("origin", "lead", "first", "rows", "skew")
_K_TILE = 64


def _grid(native: str, position: tuple[int, ...] = ()) -> dict[str, Any]:
    """The names of the kernel's statements that run once per CTA."""
    names = _integers(position)
    statements = _statements(native, 4, ("ragged_k_",))
    assert [statement.split(" = ")[0] for statement in statements[-2:]] == [
        "ragged_k_rows_low",
        "ragged_k_rows_high",
    ]
    for statement in statements:
        exec(statement, names)
    return names


def _operand_rows(grid: dict[str, Any]) -> list[tuple[int, int]]:
    """The source rows with at least one element, for each operand."""
    spans = []
    for operand in ("a", "weight"):
        first = -int(grid[f"ragged_k_{operand}_lead"])
        last = first + int(grid[f"ragged_k_{operand}_rows"])
        if f"ragged_k_{operand}_origin" in grid and "ragged_k_head" in grid:
            first -= int(grid["ragged_k_has_head"])
            last += int(grid["ragged_k_has_tail"])
        spans.append((first, last))
    return spans


def _held_run(rows: list[int], operands: list[tuple[int, int]]) -> list[int]:
    """The rows of a group, in the order the source walks them, from the
    first that some operand holds to the last one: the group's rows in the
    kernel."""
    held = [
        index
        for index, row in enumerate(rows)
        if any(low <= row < high for low, high in operands)
    ]
    return rows[held[0] : held[-1] + 1] if held else []


@functools.cache
def _metadata_statements(native: str) -> CodeType:
    """The arithmetic before the first metadata store in the generated loop."""
    first = native.index("        tcgen05_grouped_raw_start = ")
    end = native.index("        tcgen05_grouped_starts[", first)
    return compile(textwrap.dedent(native[first:end]), "<ragged-K metadata>", "exec")


def _group_metadata(
    native: str, offsets: tuple[int, ...], group: int, position: tuple[int, ...] = ()
) -> dict[str, Any]:
    names = _grid(native, position) | {
        "offsets": SimpleNamespace(
            iterator=_Field(offsets), layout=SimpleNamespace(stride=(1,))
        ),
        "tcgen05_grouped_metadata_group": _Int32(group),
    }
    exec(_metadata_statements(native), names)
    return names


def _group_interval(
    native: str, offsets: tuple[int, ...], group: int, position: tuple[int, ...] = ()
) -> tuple[int, int]:
    """The nominal tensor-map interval, before routing a wrapping group."""
    names = _group_metadata(native, offsets, group, position)
    return int(names["tcgen05_grouped_visible_start"]), int(
        names["tcgen05_grouped_visible_extent"]
    )


def _operand_reads(
    native: str,
    operand: str,
    start: int,
    k: int,
    position: tuple[int, ...] = (),
) -> tuple[int, int, list[int | None]]:
    """How the kernel reads the rows of a group of ``k`` rows from row
    ``start`` in one operand (``a``: the left one, ``weight``: the right):
    the kernel's statements, run on integers. A group's descriptor starts at
    element ``first`` of the operand and holds ``extent`` rows, and row ``i``
    of the group has the row coordinate ``row + i``: a row of the descriptor
    is read there, any other coordinate is filled with zeros.

    Returns ``(first, extent, rows)``, ``rows`` the descriptor's row at which
    each row of the group is read, ``None`` for one read as zeros.

    Asserted on the way: the three statements that make it so, that the
    descriptor has a row, and that no box row behind the group's last row
    (to the end of its last K tile) is a row of the descriptor."""
    tensormap = {"a": "b", "weight": "a"}[operand]
    names = _grid(native, position) | {
        "tcgen05_grouped_global_m_start": _Int32(start),
        "tcgen05_grouped_problem_k": _Int32(k),
    }
    for statement in _statements(native, 12, (f"ragged_k_{operand}_",)):
        exec(statement, names)
    held = (
        f"min(max(ragged_k_{operand}_end, cutlass.Int32(1)), "
        f"cutlass.Int32(ragged_k_{operand}_rows))"
    )
    assert (
        f"tcgen05_grouped_tensormap_{tensormap}_base = {operand}.iterator + "
        f"ragged_k_{operand}_first\n" in native
    )
    assert f", {held}), stride=(" in native
    assert (
        f"cute.domain_offset((0, ragged_k_{operand}_row), tma_tensor_{tensormap})"
        in native
    )
    first = int(names[f"ragged_k_{operand}_first"])
    extent = int(eval(held, names))
    row = int(names[f"ragged_k_{operand}_row"])
    assert extent >= 1
    tail = range(k, -(-k // _K_TILE) * _K_TILE)
    assert not any(0 <= row + i < extent for i in tail)
    return (
        first,
        extent,
        [row + i if 0 <= row + i < extent else None for i in range(k)],
    )


def _window_reads(
    native: str,
    operand: str,
    position: tuple[int, ...],
    start: int,
    k: int,
    *,
    pitch: int,
    features: int,
    elements: int,
) -> list[int | None]:
    """The element of a flat buffer at which the kernel reads each row of a
    group of ``k`` rows from row ``start``, ``None`` for a row it reads as
    zeros (``_operand_reads``). Asserted on the way: the descriptor lies
    inside the buffer, on a 16-byte unit."""
    first, extent, rows = _operand_reads(native, operand, start, k, position)
    assert f"stride=(cutlass.Int32(1), cutlass.Int32({pitch})))" in native
    assert first % 8 == 0
    assert first >= 0 and first + (extent - 1) * pitch + features <= elements
    return [None if row is None else first + row * pitch for row in rows]


def _matrix_reads(
    native: str,
    operand: str,
    start: int,
    k: int,
    *,
    rows: int,
    position: tuple[int, ...] = (),
) -> list[int | None]:
    """The row of a matrix of ``rows`` rows at which the kernel reads each
    row of a group of ``k`` rows from row ``start``, ``None`` for a row it
    reads as zeros (``_operand_reads``). Asserted on the way: the descriptor
    starts at the matrix's first element and lies inside the matrix."""
    first, extent, read = _operand_reads(native, operand, start, k, position)
    assert (
        f"stride=({operand}.layout.stride[1], {operand}.layout.stride[0])))" in native
    )
    assert first == 0 and extent <= rows
    return read


@cpu_render
def test_a_groups_start_and_count_are_narrowed_where_the_source_narrows_them() -> None:
    """Where a 64-bit value of the offsets meets the row tile's indices,
    which have the kernel's index type, the source narrows it: torch gives a
    value without dimensions the type of the tensor it is added to or
    compared with. Under the default 32-bit index type the kernel narrows
    the same two values: the count, which is the offsets' own 64-bit
    difference clipped at zero, and then the start. (A count the index type
    cannot hold names no rows of the source: what the kernel runs there is
    its own choice.) The values are run in
    ``test_64_bit_values_meet_the_tile_index_as_in_the_source``."""
    extent = (
        "        tcgen05_grouped_raw_extent = max(tcgen05_grouped_raw_end - "
        "tcgen05_grouped_raw_start, cutlass.Int64(0))\n"
    )
    count = (
        "        tcgen05_grouped_raw_extent = max(cutlass.Int64(cutlass.Int32("
        "tcgen05_grouped_raw_extent)), cutlass.Int64(0))\n"
    )
    start = (
        "        tcgen05_grouped_raw_start = "
        "cutlass.Int64(cutlass.Int32(tcgen05_grouped_raw_start))\n"
    )
    for native in (
        _rendered()[1],
        _rendered_windows(left=False)[1],
        _rendered_windows(left=True)[1],
    ):
        saved = (
            "        ragged_k_wide_count = tcgen05_grouped_raw_extent\n"
            if "_ragged_k.wrapped_fragment(" in native
            else ""
        )
        assert extent + saved + count + start in native
    # 32-bit offsets are the index type already, and under a 64-bit index
    # type the source's rows and its row tile are 64-bit: neither kernel
    # narrows.
    for native in (_rendered_offsets32(), _rendered_index64()):
        assert "tcgen05_grouped_raw_extent = max(tcgen05_grouped_raw_end - " in native
        assert "cutlass.Int32(tcgen05_grouped_raw_" not in native


def _tile_rows(count: int) -> int:
    """The rows the ordinary lowering of the natural source runs for a
    64-bit ``count`` under the 32-bit index type, from its loop statement,
    its lane loop and its tile mask, run on integers: the loop runs the
    tiles in front of the count as 32 bits hold it, each tile whole, and a
    lane of one is live where its 32-bit index is below the 64-bit count,
    compared in 64 bits. The live rows are the first ones (the mask falls
    with the index). Of a loop of more than two tiles the first and the last
    are run lane by lane: the tiles between hold the indices between theirs."""
    code = _rendered_ordinary()
    loop = re.search(
        r"for tile_offset_(\d+) in range\(cutlass\.Int32\(0\), (.*), "
        r"cutlass\.Int32\(_BLOCK_SIZE_\1\)\):\n"
        r" *for lane_\1 in range\((\d+)\):\n"
        r" *(indices_\1 = tile_offset_\1 \+ cutlass\.Int32\(lane_\1\))\n"
        r" *mask_\1 = (indices_\1 < (\w+))\n",
        code,
    )
    assert loop is not None
    axis, bound, block, index, mask, name = loop.groups()
    assert name in bound and f"_BLOCK_SIZE_{axis} = {block}\n" in code
    names: dict[str, Any] = {
        "cutlass": SimpleNamespace(Int32=_Int32, Int64=_Int64),
        name: count,
    }
    tiles = range(0, int(eval(bound, names)), int(block))
    if not tiles:
        return 0
    live = {}
    for offset in {tiles[0], tiles[-1]}:
        lanes = []
        for lane in range(int(block)):
            scope = names | {
                f"tile_offset_{axis}": _Int32(offset),
                f"lane_{axis}": lane,
            }
            exec(index, scope)
            lanes.append(bool(eval(mask, scope)))
        live[offset] = sum(lanes)
        assert lanes == sorted(lanes, reverse=True)
    first, last = live[tiles[0]], live[tiles[-1]]
    if first < int(block):
        # The first tile ends the live rows: no later tile has one.
        assert len(tiles) == 1 or last == 0
        return first
    assert last > 0
    return tiles[-1] + last


@dataclasses.dataclass(frozen=True)
class _Form:
    """A form of the source the lowering takes: the kernel module rendered
    for it, which operand is a window of a flat buffer (``None``: both are
    matrices), and the integer types of the offsets and of the tile
    indices."""

    native: Callable[[], str]
    left: bool | None = None
    offsets: torch.dtype = torch.int64
    index: torch.dtype = torch.int32


_FORMS = {
    "row": _Form(lambda: _rendered()[1]),
    # (the form of an arena of saved rows: a 64-bit byte position)
    "right window": _Form(lambda: _rendered_windows(left=False)[1], left=False),
    "left window": _Form(lambda: _rendered_windows(left=True)[1], left=True),
    "row, 64-bit index": _Form(_rendered_index64, index=torch.int64),
    "row, 32-bit offsets": _Form(_rendered_offsets32, offsets=torch.int32),
}


@dataclasses.dataclass(frozen=True)
class _Reads:
    """What the source reads for one group: every row of its row tile, as
    the source computes it, which is the row it reads of its matrix
    operands; and, for a window form, the buffer's elements of each row."""

    rows: list[int]
    address: torch.Tensor | None


def _source_reads(form: _Form, pair: tuple[int, int], base: int) -> _Reads | None:
    """What the source reads for the group ``pair`` delimits, for a window
    form whose base is element ``base``. The row tile walks ``count`` rows,
    the offsets' own difference, as the interpreted source does (a tile over
    a count of zero or less is empty); every expression is the source's own,
    run by torch on tensors of the types the form's kernel was bound with:
    torch promotes and wraps here as it does in the source. A tile whose
    last index is no value of the index type has no rows to compare:
    ``None``. Of a tile longer than the matrices only the first and the last
    indices are run (the rows between them lie between theirs, or the sum
    has wrapped and the last ones are below zero)."""
    offsets = torch.tensor(pair, dtype=form.offsets)
    start = offsets[0]
    count = offsets[1] - start
    walked = max(int(count), 0)
    if walked - 1 > torch.iinfo(form.index).max:
        return None
    spans = [(0, min(walked, ROWS + 8))]
    if walked > ROWS + 16:
        spans.append((walked - 8, walked))
    rows = []
    for first, last in spans:
        index = torch.arange(first, last, dtype=form.index)
        rows.append(start + index)
        assert rows[-1].dtype == form.index
    row = torch.cat(rows)
    if form.left is None:
        return _Reads(row.tolist(), None)
    if form.left:
        field = torch.tensor([0, base // 8], dtype=torch.int32)
        origin = field[1] * 8
        pitch, features = LEFT_PITCH, M
    else:
        field = torch.tensor([2 * base], dtype=torch.int64)
        origin = (field[0] // 16) * 8
        pitch, features = N, N
    feature = torch.arange(features, dtype=form.index)
    address = origin + row[:, None] * pitch + feature[None, :]
    assert address.dtype == form.index
    return _Reads(row.tolist(), address)


# What every quantity is run at: zero, both sides of 2**31, 2**32 alone and
# with low bits, 2**32 + 2**31, and two values below zero, the second with
# low 32 bits that name a row of the matrices.
_EDGES = (0, 2**31 - 1, 2**31, 2**32, 2**32 + 8, 2**32 + 2**31, -7, 90 - 2**32)


# 12 cases, form by quantity, each run at the eight values above: where a
# value of the source meets a tile index. Under the default 32-bit index
# type torch gives a value without dimensions the type of the tile indices
# it is added to or compared with:
#
#   quantity   the source                          the kernel
#   start      row = start + r.index: the low 32   raw_start =
#              bits, and the sum wraps             Int64(Int32(raw_start))
#   end        only in count = end - start, the    raw_end - raw_start in the
#              offsets' own difference             offsets' type
#   count      hl.tile(count): count rows, none    raw_extent = max(Int64(
#              for a count <= 0                    Int32(max(raw_end -
#                                                  raw_start, 0))), 0)
#   base       (field[i] // d) * s in the field's  origin = Int64(Int32(the
#              type, then the low 32 bits where    same expression in the
#              added to the row term               field's type))
#   pitch      row[:, None] * pitch: a 32-bit      a 64-bit product; the
#   product    product                             bind declines rows *
#                                                  pitch >= 2**31
#              (test_window_rows_stay_inside_the_index_type)
#
# The start runs a group of 5 rows from the value, the count a group from
# row 0 (its end is the value), the base rows 3 to 7 at the value in whole
# 16-byte units. Every cell has one of three classes:
# - "equal", where every read of the source is inside its operands: the
#   kernel walks the source's rows and addresses its elements.
# - declined at bind: the pitch product, which no device value decides, and
#   the four kernels with a masked load
#   (``test_a_masked_load_keeps_the_ordinary_lowering``); neither is a cell
#   here.
# - "outside", where the source itself indexes outside its operands (a row
#   in front of a matrix or past it, an element the buffer does not hold).
#   Such a read has no one value (KNOWN_GAPS.md,
#   ``index-tensor-out-of-bounds``: the ordinary lowering reads in front of
#   a tensor and masks to zero past its end, reference mode reads the edge
#   element). The kernel reads inside its operands and nothing else, and no
#   operand's extent takes a row out of a group: its rows are the source's
#   rows with at least one present element. Within those rows it reads the
#   valid features and fills missing ones with zero. A nonfinite value on
#   the other side still participates in the product.
# A count is the source's row count where the index type holds it, and the
# kernel's statement is that count. A count of 2**31 or more is no value of
# the index type: the interpreted source walks every row of it, past the
# matrices, and those cells are outside. The ordinary lowering launches
# tiles using the positive low count and tests their lanes against the
# original 64-bit count. A flat buffer follows that rule at its K tile
# size. The matrix-only lowering keeps its original low-count interval.
# Under a 64-bit index type nothing is narrowed on either side; 32-bit
# offsets hold three of the values ("-" for the others) and their sums wrap
# on both sides.
_FAMILY = (
    #                  0     2**31-1 2**31   2**32   +8      +2**31  -7    90-2**32
    ("row", "start", "equal outside outside equal equal outside outside equal"),
    ("row", "count", "equal outside outside outside outside outside equal equal"),
    # Rows 90 to 94 are past the 80 rows this buffer holds: zeros here, as
    # in the ordinary lowering.
    (
        "right window",
        "start",
        "equal outside outside equal equal outside outside outside",
    ),
    (
        "right window",
        "count",
        "equal outside outside outside outside outside equal equal",
    ),
    ("right window", "base", "equal outside outside equal equal outside equal   equal"),
    ("left window", "start", "equal outside outside equal equal outside outside equal"),
    (
        "left window",
        "count",
        "equal outside outside outside outside outside equal equal",
    ),
    ("left window", "base", "equal outside outside equal equal outside equal   equal"),
    (
        "row, 64-bit index",
        "start",
        "equal outside outside outside outside outside outside outside",
    ),
    (
        "row, 64-bit index",
        "count",
        "equal outside outside outside outside outside equal   equal",
    ),
    ("row, 32-bit offsets", "start", "equal outside - - - - outside -"),
    ("row, 32-bit offsets", "count", "equal outside - - - - equal -"),
)


@cpu_render
@pytest.mark.parametrize(
    ("form", "quantity", "classes"),
    _FAMILY,
    ids=[
        f"{form}-{quantity}".replace(",", "").replace(" ", "_")
        for form, quantity, _classes in _FAMILY
    ],
)
def test_64_bit_values_meet_the_tile_index_as_in_the_source(
    form: str, quantity: str, classes: str
) -> None:
    kind = _FORMS[form]
    native = kind.native()
    narrow = kind.offsets is torch.int32
    top = torch.iinfo(kind.index).max
    for value, expected in zip(_EDGES, classes.split(), strict=True):
        if expected == "-":
            assert narrow and _wrapped(value) != value
            continue
        pair, base = (0, value), 0
        if quantity == "start":
            pair = (value, _wrapped(value + 5) if narrow else value + 5)
        elif quantity == "base":
            pair, base = (3, 8), value // 8 * 8
        reads = _source_reads(kind, pair, base)
        field: tuple[int, ...] = ()
        operand, pitch, features, elements = "", 0, 0, 0
        if kind.left is not None:
            operand, field, pitch, features, elements = (
                ("a", (0, base // 8), LEFT_PITCH, M, LEFT_ELEMENTS)
                if kind.left
                else ("weight", (2 * base,), N, N, BUFFER_ROWS * N)
            )
        grid = _grid(native, field)
        low, high = grid["ragged_k_rows_low"], grid["ragged_k_rows_high"]
        spans = _operand_rows(grid)
        first_row, k = _group_interval(native, (*pair, pair[1], pair[1]), 0, field)
        # Every class: the kernel's rows lie between the first and the last
        # row some operand holds, and it reads inside its operands: a
        # matrix's descriptor lies inside the matrix and a buffer's inside
        # the buffer (``_matrix_reads``, ``_window_reads``).
        assert low <= first_row and first_row + k <= high
        walked = list(range(first_row, first_row + k))
        read_at = None
        matrices = {"a", "weight"} - {operand}
        rows_at = {
            matrix: _matrix_reads(
                native, matrix, first_row, k, rows=ROWS, position=field
            )
            for matrix in matrices
        }
        if kind.left is not None:
            read_at = _window_reads(
                native,
                operand,
                field,
                first_row,
                k,
                pitch=pitch,
                features=features,
                elements=elements,
            )
        # The cell's class is the source's: whether every read of it is
        # inside its operands.
        inside = reads is not None and all(0 <= row < ROWS for row in reads.rows)
        within = None
        if reads is not None and reads.address is not None:
            within = ((reads.address >= 0) & (reads.address < elements)).all(dim=1)
            inside = inside and bool(within.all())
        assert ("equal" if inside else "outside") == expected, value
        if quantity == "count" and value > top and not inside:
            # An unrepresentable count still produces only the tiles in
            # front of its positive low bits. For a flat operand the wide
            # lane predicate covers all lanes of the last scheduled K tile.
            wrapped = max(_wrapped(value), 0)
            active = wrapped if kind.left is None else -(-wrapped // _K_TILE) * _K_TILE
            assert walked == list(range(min(active, high))), value
            tile = _tile_rows(value)
            assert tile >= wrapped, value
            if value == 2**32 + 8:
                assert (wrapped, tile > wrapped) == (8, True)
            continue
        # Everywhere else, row by row. The kernel's rows are the source's
        # from the first that some operand holds to the last one. A matrix's
        # row is read in place where the matrix holds it and as zeros where
        # it does not; of a buffer the kernel reads a row at the source's
        # elements where the buffer holds all of them, and as zeros where it
        # does not. In an "equal" cell those are all the source's rows, each
        # read whole in both operands.
        assert reads is not None
        assert walked == _held_run(reads.rows, spans), value
        for read in rows_at.values():
            assert read == [row if 0 <= row < ROWS else None for row in walked], value
        if read_at is not None:
            assert reads.address is not None and within is not None
            source = {
                row: (address, bool(whole))
                for row, address, whole in zip(
                    reads.rows, reads.address, within, strict=True
                )
            }
            for row, element in zip(walked, read_at, strict=True):
                address, whole = source[row]
                assert (element is not None) == whole, (value, row)
                if element is not None:
                    assert torch.equal(
                        address.to(torch.int64),
                        element + torch.arange(features, dtype=torch.int64),
                    ), (value, row)
        if inside:
            assert walked == reads.rows
            assert not any(None in read for read in rows_at.values())
            assert read_at is None or None not in read_at
        if inside and quantity == "count" and top < torch.iinfo(kind.offsets).max:
            # ... and an "equal" count is the rows of the ordinary lowering's
            # tiles.
            assert _tile_rows(value) == len(walked), value


def _model_facts(bound: BoundKernel) -> tuple[object, ...]:
    """What a bind recorded of its device model, and what the planner's
    seams hold where it is called (each read through its module, as the
    compiler reads it): the capability and SM count on the bound kernel,
    the SM count of the matmul gates, the shared-memory capacity, the
    tcgen05 budget and the reduction budget, and the hardware."""
    device = torch.device("cpu")
    hardware = _hardware.get_hardware_info()
    return (
        bound.config_spec.target_device_capability,
        bound.config_spec.num_sm,
        search_plan._cuda_num_sms_or_zero(device),
        target_facts.per_cta_smem_capacity_bytes(device),
        target_facts.per_cta_smem_budget_bytes(device),
        thread_budget.shared_memory_budget_bytes(),
        (hardware.hardware_name, hardware.compute_capability),
    )


@cpu_render
def test_each_device_model_binds_and_renders_on_its_own_facts() -> None:
    """This module binds with ``Kernel._bind_isolated`` under a device model
    (never with a helper that fixes a model of its own): the B200 of the
    module's mark, and the GB300 of ``_gb300`` where a test asks for both.
    Each bind records its model's capability and SM count, and the planner
    reads that model's facts where the kernel is bound and rendered. The
    GB300 model sets every fact the B200 one sets, so nothing of the outer
    model is left inside it, and the outer one is back behind it."""
    # (the tcgen05 budget is the one a device derives: the 232,448 bytes of
    # its capacity less the 28,672 of the AB reserve)
    b200 = ((10, 0), 148, 148, 232448, 203776, 232448, ("NVIDIA B200", "sm100"))
    gb300 = ((10, 3), 152, 152, 232448, 203776, 232448, ("NVIDIA GB300", "sm103"))
    outer = _bind(_row_contraction, _args())
    assert _model_facts(outer) == b200
    with _gb300():
        inner, bound_facts, code = _rendered_gb300()
        assert bound_facts == gb300
        # The render of the lowering under the model it was bound for.
        assert _embedded_sources(code)
        assert _model_facts(inner) == gb300
    assert _model_facts(outer) == b200
    assert _model_facts(_bind(_row_contraction, _args())) == b200


@cpu_render
def test_the_template_is_compiled_as_a_bind_that_is_not_held() -> None:
    """The packed template is compiled over stand-in tensors that no launch
    uses, in an environment of its own. The worklist lowering asks of it
    whether its bind is held (``cute_mma._held_bind_proven``: every tensor
    within the reach of its row indices, in a bind whose key holds its host
    code and its caller), and the answer is no under either index type. The
    template's bind has no example inputs: under 32-bit row indices its
    tensors are not proven within reach, and under 64-bit ones, which reach
    every element, no key holds a caller. The kernel does not rest on the
    answer: with every ask answered yes the module is the plain one, on
    either device model and under either index type. What bounds the tensors
    that the kernel addresses is the proof of this lowering."""
    real = cute_mma._index_reach_proven
    real_held = cute_mma._held_bind_proven

    def forced(
        bound: BoundKernel,
    ) -> tuple[str, list[tuple[str, bool, bool, bool, Any]]]:
        """``bound``'s module with every ask answered yes, and each ask: the
        function, whether it was of the kernel's own environment, the
        reach's real answer, the held proof's real answer and what the
        bind's key does not hold."""
        asked: list[tuple[str, bool, bool, bool, Any]] = []

        def yes(name: str) -> Callable[..., bool]:
            def recorded(env: CompileEnvironment, **kwargs: Any) -> bool:
                unheld = cute_env_state(env).unheld_host_value
                # The held proof asks the reach through its module: its own
                # answer is the one it gives over the real reach.
                with patch.object(cute_mma, "_index_reach_proven", real):
                    held = real_held(env)
                asked.append(
                    (name, env is bound.env, real(env, **kwargs), held, unheld)
                )
                return True

            return recorded

        with (
            patch.object(cute_mma, "_index_reach_proven", yes("reach")),
            patch.object(cute_mma, "_held_bind_proven", yes("held")),
        ):
            return bound.to_code(_config()), asked

    def check(bound: BoundKernel, *, reach: bool) -> str:
        """The forced module of ``bound``, whose template's reach is
        ``reach`` and whose template is held under neither index type."""
        code, asked = forced(bound)
        assert "held" in {name for name, *_ in asked}
        for _name, of_the_kernel, answer, held, unheld in asked:
            assert not of_the_kernel
            assert answer is reach
            assert held is False
            assert unheld is not None
        return code

    bound = _bind(_row_contraction, _args())
    assert bound.env.index_dtype is torch.int32
    assert check(bound, reach=False) == _rendered()[0]
    with _gb300():
        inner = _bind(_row_contraction, _args())
        assert check(inner, reach=False) == _rendered_gb300()[2]
    wide = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    (native,) = _embedded_sources(check(_bind(wide, _args()), reach=True))
    assert native == _rendered_index64()


@cpu_render
def test_natural_row_contraction_is_proved() -> None:
    bound = _bind(_row_contraction, _args())
    proof = _proof(bound)
    assert proof is not None
    assert (proof.groups, proof.m, proof.n, proof.rows) == (GROUPS, M, N, ROWS)
    assert (
        proof.lhs_expression,
        proof.rhs_expression,
        proof.offsets_expression,
        proof.output_expression,
    ) == ("lhs", "rhs", "offsets", "out")
    assert bound.config_spec.cute_ragged_k_gemm_facts is not None
    assert "cute_ragged_k_gemm" in bound.config_spec.autotuner_heuristics
    assert (proof.lhs_rows, proof.rhs_rows) == (ROWS, ROWS)
    # Each operand's own rows; the seeds take a binding's K from the fewest
    # a matrix holds.
    short = _args()
    short = (short[0], torch.empty((ROWS - 32, N), dtype=torch.bfloat16), *short[2:])
    uneven = cast("Any", _proof(_bind(_row_contraction, short)))
    assert (uneven.lhs_rows, uneven.rhs_rows, uneven.rows) == (
        ROWS,
        ROWS - 32,
        ROWS - 32,
    )


@cpu_render
def test_default_config_is_unchanged_and_the_lowering_is_seeded() -> None:
    bound = _bind(_row_contraction, _args())
    spec = bound.config_spec
    default = spec.default_config()
    assert not any(key.startswith("cute_ragged_k") for key in default.config)
    assert "tcgen05" not in _rendered_ordinary()
    seeds = [
        seed for seed in spec.compiler_seed_configs if seed.get("cute_ragged_k_gemm")
    ]
    deepest = max_ragged_k_stages((256, 256, 64), 232448, groups=GROUPS)
    assert deepest == 6
    # The default epilogue at its deepest and default operand pipelines, then
    # the other epilogues at the default depth, which each of them leaves;
    # the matrices hold 32 rows a group, half a K tile, so the largest
    # epilogue also gets the short ring.
    assert [
        (
            seed.block_sizes,
            seed["cute_ragged_k_stages"],
            seed.get("cute_ragged_k_store_rows", 32),
            seed.get("cute_ragged_k_store_stages", 2),
        )
        for seed in seeds
    ] == [
        ([256, 256, 64], deepest, 32, 2),
        ([256, 256, 64], 5, 32, 2),
        ([256, 256, 64], 5, 32, 4),
        ([256, 256, 64], 5, 64, 2),
        ([256, 256, 64], 5, 64, 4),
        ([256, 256, 64], STAGES_SHORT, 64, 4),
    ]
    for seed in seeds:
        assert spec.normalized_config(seed) == seed
    # A config that never names the knob keeps the ordinary lowering.
    plain = spec.normalized_config(helion.Config(block_sizes=[32, 32, 16]))
    assert plain.get("cute_ragged_k_gemm", False) is False
    assert "tcgen05" not in bound.to_code(plain)


@cpu_render
def test_the_short_ring_is_seeded_up_to_one_k_tile_of_rows_a_group() -> None:
    """A group's reduction is at most one K tile long, on average, while the
    matrices hold no more than 64 rows a group; one row more and no seed is
    shallower than the default depth.  The short seed renders: three operand
    stages beside four 64-row boxes."""

    def depths(rows: int) -> list[tuple[int, int, int]]:
        spec = _bind(_row_contraction, _args(rows=rows)).config_spec
        facts = ragged_k_facts_of(spec)
        assert facts is not None
        assert facts.short_tiles == (((256, 256, 64),) if rows <= GROUPS * 64 else ())
        return [
            (
                seed["cute_ragged_k_stages"],
                seed.get("cute_ragged_k_store_rows", 32),
                seed.get("cute_ragged_k_store_stages", 2),
            )
            for seed in spec.compiler_seed_configs
            if seed.get("cute_ragged_k_gemm")
        ]

    deep = [(6, 32, 2), (5, 32, 2), (5, 32, 4), (5, 64, 2), (5, 64, 4)]
    assert depths(GROUPS * 64) == [*deep, (STAGES_SHORT, 64, 4)]
    assert depths(GROUPS * 64 + 1) == deep
    bound = _bind(_row_contraction, _args(rows=GROUPS * 64))
    (short,) = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.get("cute_ragged_k_stages") == STAGES_SHORT
    ]
    (native,) = _embedded_sources(bound.to_code(short))
    _grouped, operands, store, _guard = wrapper_plans(native)
    assert operands["ab_stage_count"] == STAGES_SHORT
    assert (store["epi_tile_n"], store["c_stage_count"]) == (64, 4)


@cpu_render
def test_generated_kernel_reads_both_operands_in_place() -> None:
    code, native, _template_grouped = _rendered()
    # One launch of one kernel on the caller's tensors: no packing launch.
    host = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == "_row_contraction"
    )
    calls = [
        ast.unparse(node)
        for node in ast.walk(host)
        if isinstance(node, ast.Call) and "_launcher" in ast.unparse(node)
    ]
    launch = (
        "_helion_ragged_k_native._ragged_k_grouped_gemm(lhs, rhs, offsets, "
        f"out.view({GROUPS * M}, {N}), _launcher=_launcher)"
    )
    assert calls == [launch]
    assert (
        "_row_contraction._helion_cute_kernels = "
        "(_helion_ragged_k_native._helion__row_contraction,)" in code
    )
    # The device kernel is named after the user's function.
    assert native.count("_launcher(_helion__row_contraction, ") == 1
    assert "def _helion__row_contraction(offsets, a, weight, out, " in native
    # Both physical operands are M/N-major, in shared memory as in memory.
    major = "cute.nvgpu.OperandMajorMode."
    assert f"{major}MN, {major}MN, cutlass.Float32" in native
    assert f"{major}K" not in native and "is_k_major" not in native
    assert "CtaGroup.TWO, (256, 256)" in native
    # A group's K is its run from its first row that some operand holds to
    # its last
    # (``test_a_groups_rows_are_its_run_among_the_rows_some_operand_holds``);
    # its M is the output's row extent.
    group = "cutlass.Int32(tcgen05_grouped_metadata_group)"
    assert (
        "        tcgen05_grouped_visible_start = cutlass.Int64(ragged_k_rows_first)\n"
        "        tcgen05_grouped_visible_end = cutlass.Int64(ragged_k_rows_last)\n"
        in native
    )
    assert (
        f"tcgen05_grouped_problem_sizes[{group}, cutlass.Int32(1)] = "
        f"cutlass.Int32({M})" in native
    )
    assert (
        f"tcgen05_grouped_problem_sizes[{group}, cutlass.Int32(2)] = "
        "cutlass.Int32(tcgen05_grouped_visible_extent)" in native
    )
    # Per-group descriptors: each operand's rows from its first to the
    # group's last, with the feature axis first
    # (``test_operands_are_read_on_their_grids``); the loops run over K.
    assert (
        "cute.make_layout((tcgen05_grouped_problem_n, min(max(ragged_k_weight_end, "
        "cutlass.Int32(1)), cutlass.Int32(ragged_k_weight_rows))), "
        "stride=(weight.layout.stride[1], weight.layout.stride[0]))" in native
    )
    assert (
        "cute.make_layout((tcgen05_grouped_problem_m, min(max(ragged_k_a_end, "
        "cutlass.Int32(1)), cutlass.Int32(ragged_k_a_rows))), "
        "stride=(a.layout.stride[1], a.layout.stride[0]))" in native
    )
    assert (
        native.count(
            "for tile_offset_2 in cutlass.range(cutlass.Int32(0), "
            "tcgen05_grouped_problem_k, cutlass.Int32(_BLOCK_SIZE_2), unroll=1):"
        )
        == 2
    )
    # The pipeline's roles hold no statement for a group without rows: no
    # tile of one reaches them
    # (``test_rowless_tiles_leave_the_pipeline_for_the_spare_warp``), so the
    # worklist's own barrier, commit and store statements stand.
    assert "tcgen05_grouped_problem_k == cutlass.Int32(0)" not in native
    assert "tcgen05_grouped_problem_k != cutlass.Int32(0)" not in native
    assert "tcgen05_acc_pipeline.sync_object_full.arrive_mbarrier(" not in native
    assert native.count("tcgen05_acc_pipeline.producer_commit(") == 1
    # Every group stores its own plane.
    assert (
        "tcgen05_grouped_d_tensormap_base = out.iterator + "
        f"cutlass.Int32(tcgen05_grouped_metadata_idx * cutlass.Int32({M})) * "
        "cutlass.Int32(out.layout.stride[0])" in native
    )
    grouped, operands, store, _guard = wrapper_plans(native)
    assert grouped[RAGGED_K_PLAN_KEY] == (ROWS, ROWS)
    assert grouped["ragged_k_d_idx"] == store["d_idx"] == 3
    assert "ragged_k_fetch_windows" not in grouped
    assert grouped["ragged_k_dtype"] == "torch.bfloat16"
    assert (grouped["orientation"], grouped["cluster_m"]) == ("nm", 2)
    assert (grouped["m_size"], grouped["n_size"]) == (GROUPS * M, N)
    assert (operands["a_k_major"], operands["b_k_major"]) == (False, False)
    assert (operands["lhs_tma_order"], operands["rhs_tma_order"]) == ((1, 0), (1, 0))
    assert operands["ab_stage_count"] == 5


class _Elements:
    """A pointer of the rowless-tile statements, counted in elements."""

    def __init__(self, element: int) -> None:
        self.element = element

    def __add__(self, offset: int) -> _Elements:
        return _Elements(self.element + offset)

    def toint(self) -> int:
        return self.element


# 3 cases, output rows by columns in whole tiles: more row tiles than column
# tiles (the fixture), fewer (the worklist then walks a group's column tiles
# first and renumbers both tile indices), and as many.
@cpu_render
@pytest.mark.parametrize(("m", "n"), [(M, N), (256, 768), (512, 512)])
def test_rowless_tiles_leave_the_pipeline_for_the_spare_warp(m: int, n: int) -> None:
    """A worker takes its tiles in step from a one-tile mailbox, so a tile of
    a group without rows would wait its turn to store zeros. The scheduler
    warp publishes only tiles of groups with rows; the block's eighth warp,
    which has no role, walks the worker's own tile sequence and stores each
    rowless tile's zeros itself. Its statements, run here for every tile and
    lane of both CTAs, write a group's plane exactly once in 16-byte stores."""
    if (m, n) == (M, N):
        native = _rendered()[1]
    elif (m, n) == (256, 768):
        native = _rendered_small_output()[1]
    else:
        code = _bind(_row_contraction, _args(m=m, n=n)).to_code(_config())
        (native,) = _embedded_sources(code)
    tile = "tcgen05_grouped_selected_work_tile"
    assert (
        f"        while {tile}.is_valid_tile:\n"
        f"            if {tile}.group_search_result.problem_shape_k != cutlass.Int32(0):\n"
        "                if cute.arch.lane_idx() == cutlass.Int32(0):\n"
        "                    tcgen05_sched_pipeline.producer_acquire(" in native
    )
    # An unpublished tile advances the walk, not the mailbox.
    assert (
        "                    tcgen05_sched_pipeline.producer_commit(tcgen05_sched_pipeline_producer_state)\n"
        "                tcgen05_sched_pipeline_producer_state.advance()\n"
        "                cute.arch.sync_warp()\n"
        "            tcgen05_grouped_selected_sched.advance_to_next_work()\n" in native
    )
    # Warps 0 to 6 have the template's roles in a block of eight.
    assert "block=(32, 8, 1), cute_compile_options=" in native
    spare = "    if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(7):\n"
    assert native.count(spare) == 1 and native.count("cutlass.Int32(7):") == 1
    # The stores have no wait of their own: every thread waits for the
    # stream's previous kernel at the kernel's entry.
    assert "\n    cute.arch.griddepcontrol_wait()\n" in native[: native.index(spare)]
    block = native[native.index(spare) :]
    block = block[: block.index("    if tcgen05_tma_warp:\n")]
    # The same walk as the scheduler warp's, from the kernel's first tile.
    walks = [
        line.split(" = ", 1)[1]
        for line in native.splitlines()
        if "StaticPersistentGroupTileScheduler.create(" in line
    ]
    assert len(walks) == 2 and walks[0] == walks[1]
    assert "sched_pipeline" not in block and "tcgen05_work_tile_smem" not in block
    head = (
        "            if ragged_k_rowless_tile.group_search_result.problem_shape_k "
        "== cutlass.Int32(0):\n"
    )
    tail = "            ragged_k_rowless_sched.advance_to_next_work()\n"
    assert block.count(head) == 1 and block.count(tail) == 1
    program = compile(
        textwrap.dedent(block[block.index(head) + len(head) : block.index(tail)]),
        "<rowless tile>",
        "exec",
    )
    stores: list[tuple[int, int]] = []

    def make_ptr(dtype: object, address: int, space: str, assumed_align: int) -> int:
        assert (space, assumed_align) == ("gmem", 16)
        return address

    values = {
        "cutlass": SimpleNamespace(
            Int32=int,
            BFloat16="bf16",
            range=lambda start, stop, step, unroll: range(start, stop, step),
        ),
        "cute": SimpleNamespace(
            AddressSpace=SimpleNamespace(gmem="gmem"),
            make_ptr=make_ptr,
            make_layout=lambda shape, stride: shape[0],
            make_tensor=lambda pointer, layout: (pointer, layout),
            autovec_copy=lambda source, target: stores.append(target),
        ),
        "out": SimpleNamespace(
            iterator=_Elements(0), layout=SimpleNamespace(stride=(n, 1))
        ),
        "ragged_k_rowless_zeros": "zeros",
    }
    group = GROUPS - 1
    for row_tile, half_tile, lane in itertools.product(
        range(m // 256), range(2 * (n // 256)), range(32)
    ):
        # A CTA's own tile index along the two-CTA dimension: the cluster's
        # tile twice, plus the CTA's rank.
        result = SimpleNamespace(
            group_idx=group,
            cta_tile_idx_m=half_tile,
            cta_tile_idx_n=row_tile,
            problem_shape_m=n,
            problem_shape_n=m,
            problem_shape_k=0,
        )
        exec(
            program,
            values
            | {
                "ragged_k_rowless_tile": SimpleNamespace(group_search_result=result),
                "ragged_k_rowless_lane": lane,
            },
        )
    # 16 bytes a store, two row segments of a CTA's half a warp instruction.
    assert len(stores) == m * n // 8
    assert all(width == 8 and address % 8 == 0 for address, width in stores)
    elements = sorted(
        element
        for address, width in stores
        for element in range(address, address + width)
    )
    assert elements == list(range(group * m * n, (group + 1) * m * n))


@cpu_render
def test_rowless_tile_stores_are_refused_outside_their_bounds() -> None:
    """The zero stores are plain global writes, so the rewrite refuses by
    name what a TensorMap would bound: an output of partial tiles, an element
    offset past Int32, an output of another dtype than the operands', and a
    kernel whose threads wait for the previous kernel in their roles only."""
    proof = _proof(_bind(_row_contraction, _args()))
    assert proof is not None
    schedule = RaggedKGemmSchedule(256, 256, 64, 4)
    native = _rendered()[1]
    for unbounded in (
        dataclasses.replace(proof, m=M + 128),
        dataclasses.replace(proof, n=N + 128),
        dataclasses.replace(proof, groups=(1 << 31) // (M * N)),
        dataclasses.replace(proof, output=torch.empty(0, dtype=torch.float16)),
    ):
        with pytest.raises(BackendUnsupported, match="fewer than 2\\*\\*31 elements"):
            rewrite_rowless_tiles(native, unbounded, schedule)
    wait = "\n    cute.arch.griddepcontrol_wait()\n"
    assert native.count(wait) == 1 and native.count("griddepcontrol_wait()") == 2
    with pytest.raises(BackendUnsupported, match="wait at the kernel's entry"):
        rewrite_rowless_tiles(native.replace(wait, "\n"), proof, schedule)


@pytest.mark.slow
def test_rowless_tiles_compile_to_16_byte_stores_of_zero(tmp_path: Path) -> None:
    """The kernel compiled for a GB300 without a device (the launcher's
    schema over host stand-ins for the operands and the descriptor
    workspace). Every other output byte leaves through TMA, so the zeros of
    the rowless tiles are the kernel's only plain global stores: 16 bytes of
    the zero register each, as many as the store loop is unrolled."""
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    args = _args()
    with cute_epilogue.gb300_render_target():
        # Compile a hinted TMA store and check the spare warp still zeros
        # empty groups with its ordinary 16-byte global stores.
        code = _bind(_row_contraction, args).to_code(
            _config(cute_store_policy="streaming")
        )
    source = tmp_path / "row_contraction.py"
    source.write_text(code)
    workspace = torch.empty((152, 3, 128), dtype=torch.uint8).as_subclass(HostStorage)
    with patch.object(
        launcher, "_tcgen05_grouped_dynamic_tensormap_workspace", return_value=workspace
    ):
        (cubin,) = cute_offline.offline_cubins(
            source,
            _row_contraction.name,
            tuple(tensor.as_subclass(HostStorage) for tensor in args),
            target=cute_epilogue.gb300_render_target,
            arch="sm_103a",
            num_sm=152,
        )
    stores = [
        text
        for text in sass_check.instructions(sass_check.disassemble(cubin))
        if text.startswith("STG")
    ]
    assert len(stores) == 4
    assert all(
        text.startswith("STG.E.128 ") and text.endswith(", RZ") for text in stores
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["right window, one row", "left window, one row"])
def test_a_one_row_view_keeps_a_tiles_row_coordinate(
    name: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A flat buffer's descriptor view is built for the plan's static rows:
    one row, beside a buffer that holds one. CuTe drops a mode of one static
    element from the coordinate tensor it makes beside a descriptor, and
    ``cute.domain_offset((0, row), ...)`` of that tensor offsets nothing:
    every tile would read the buffer's first row, whatever its row. The
    wrapper rebuilds the coordinate tensor of a one-row view with its row
    mode. The kernel compiled for a GB300 without a device: the coordinate
    tensor it offsets, printed while the kernel is traced, has both modes
    and carries the row."""
    table = _TABLES[name]
    operand, tensormap = (("a", "b"), ("weight", "a"))[cast("int", table.window)]
    features = (M, N)[cast("int", table.window)]
    plain = _table_operands(table, _Cell("", (0, 0, 0, 0)), torch.device("cpu"), 0.0)
    args = _table_args(table, table.cells[0], plain)
    with cute_epilogue.gb300_render_target():
        code = _bind(table.source, args).to_code(_config())
    (native,) = _embedded_sources(code)
    plans = wrapper_plans(native)[1]
    assert plans["rhs_tma_flat" if table.window == 0 else "lhs_tma_flat"][1] == 1
    view = f"            g{tensormap.upper()}_tma = cute.local_tile("
    offset = f"cute.domain_offset((0, ragged_k_{operand}_row), tma_tensor_{tensormap})"
    assert native.count(view + offset) == 1 and repr(native) in code
    traced = native.replace(
        view, f"            print('ROW COORDINATES', {offset})\n{view}"
    )
    source = tmp_path / "one_row_view.py"
    source.write_text(code.replace(repr(native), repr(traced)))
    workspace = torch.empty((152, 3, 128), dtype=torch.uint8).as_subclass(HostStorage)
    with patch.object(
        launcher, "_tcgen05_grouped_dynamic_tensormap_workspace", return_value=workspace
    ):
        cute_offline.offline_cubins(
            source,
            table.source.name,
            tuple(tensor.as_subclass(HostStorage) for tensor in args),
            target=cute_epilogue.gb300_render_target,
            arch="sm_103a",
            num_sm=152,
        )
    printed = set(re.findall(r"ROW COORDINATES (.*)", capfd.readouterr().out))
    # Two coordinates, the second one the tile's row, over a layout that
    # still has a row mode: the one a two-row view has.
    assert printed == {f"tensor<(0,?) o ({features},2):(1@0,1@1)>"}


@cpu_render
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("computed", [True, False])
def test_a_masked_load_keeps_the_ordinary_lowering(
    computed: bool, window: bool
) -> None:
    """The lowering takes the source's plain subscripts. ``hl.load(...,
    extra_mask=...)`` checks every element it loads against its tensor's
    bounds and reads the ones outside as zeros, under a mask that is a value
    of its own: a row a flat buffer ends inside keeps its elements in front
    of the end, where a descriptor holds whole rows or none of a row, and
    the proof reads no mask. A masked load is declined at bind, of a
    matrix's rows and of a buffer's alike: the kernel is no proved program,
    is offered nothing of the lowering, is refused a config that asks for it
    and renders its ordinary lowering.

    ``computed``: the mask is a value computed for it (the row tile's
    bound), a statement beside the natural source's. Otherwise it is a
    value the natural source computes too, the group's first row: nothing
    but the load itself tells that program from the natural source.

    The two kernels of the second kind have an integer mask, which the
    readers of a mask do not read alike (``KNOWN_GAPS.md``,
    non-boolean-extra-mask). They are bound and rendered here, under CuTe,
    to show that the proof declines a masked load; nothing runs them, in
    reference mode or on a device."""
    masked = {
        (True, False): _masked_row_contraction,
        (True, True): _masked_window_contraction,
        (False, False): _start_masked_row_contraction,
        (False, True): _start_masked_window_contraction,
    }
    kernel, plain, args = (
        (masked[computed, True], _left_window_contraction, _left_window_args())
        if window
        else (masked[computed, False], _row_contraction, _args())
    )
    assert _proof(_bind(plain, args)) is not None
    bound = _bind(kernel, args)
    spec = bound.config_spec
    assert _proof(bound) is None
    assert spec.cute_ragged_k_gemm_facts is None
    assert spec.cute_ragged_k_gemm_refusal is None
    assert not any(
        seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="cute_ragged_k_gemm requires a proved"):
        spec.normalized_config(_config())
    assert "tcgen05" not in bound.to_code(spec.default_config())


@cpu_render
def test_a_tile_index_in_a_subscript_is_the_same_program() -> None:
    """A subscript that names a tile and one that names its ``.index`` are
    one access in the device IR the proof reads: the spelled source is the
    same candidate, with the natural source's default, its seeds and its
    kernel."""
    plain = _bind(_row_contraction, _args())
    spelled = _bind(_spelled_row_contraction, _args())
    assert _proof(spelled) is not None
    assert spelled.config_spec.cute_ragged_k_gemm_facts is not None
    assert spelled.config_spec.default_config() == plain.config_spec.default_config()
    seeds = [seed.config for seed in spelled.config_spec.compiler_seed_configs]
    assert seeds == [seed.config for seed in plain.config_spec.compiler_seed_configs]
    assert any(seed.get("cute_ragged_k_gemm") for seed in seeds)
    (native,) = _embedded_sources(spelled.to_code(_config()))
    assert (
        native.replace("_spelled_row_contraction", "_row_contraction") == _rendered()[1]
    )


@cpu_render
@pytest.mark.parametrize("stages", (2, 6))
def test_pipeline_depth_follows_the_knob(stages: int) -> None:
    native = _rendered_depth(stages)
    assert (
        f"make_smem_layout_b(tiled_mma, (256, 256, 64), cutlass.BFloat16, {stages})"
        in native
    )
    assert wrapper_plans(native)[1]["ab_stage_count"] == stages


@cpu_render
@pytest.mark.parametrize(("rows", "ring"), ((64, 2), (32, 4), (64, 4)))
def test_epilogue_follows_the_knobs(rows: int, ring: int) -> None:
    # Against the default epilogue at the same (default) depth.
    plain = _rendered()[1]
    code = _bind(_row_contraction, _args()).to_code(
        _config(cute_ragged_k_store_rows=rows, cute_ragged_k_store_stages=ring)
    )
    (native,) = _embedded_sources(code)
    # The accumulator load, both epilogue tiles, the staging ring and its
    # buffer index: nothing else of the kernel changes.
    tile = f"(cute.make_layout(128), cute.make_layout({rows}))"
    assert native.count(tile) == 2
    assert f"Ld16x256bOp(cute.nvgpu.tcgen05.Repetition.x{rows // 8})" in native
    assert f"PipelineTmaStore.create(num_stages={ring}, " in native
    assert f"tcgen05_store_epi_tile, {ring})" in native
    assert f"+ cutlass.Int32(_tcgen05_subtile)) % cutlass.Int32({ring})\n" in native
    changed = [
        (old, new)
        for old, new in zip(plain.splitlines(), native.splitlines(), strict=True)
        if old != new
    ]
    assert len(changed) == 1 + 3 * (rows != 32) + 3 * (ring != 2)
    store = wrapper_plans(native)[2]
    assert (store["epi_tile_m"], store["epi_tile_n"], store["d_store_box_n"]) == (
        128,
        rows,
        rows,
    )
    assert store["c_stage_count"] == ring
    assert wrapper_plans(plain)[2]["c_stage_count"] == 2
    assert wrapper_plans(plain)[2]["epi_tile_n"] == 32


@cpu_render
def test_tma_store_priority() -> None:
    # GB300 offers all three policies. On B200 l2_evict_last normalizes to default.
    with _gb300():
        bound = _bind(_window_row_contraction, _window_args())
        search = ConfigGeneration(bound.config_spec)
        for policy, priority in (
            ("default", None),
            ("streaming", "evict_first"),
            ("l2_evict_last", "evict_last"),
        ):
            request = _config(cute_store_policy=policy, cute_pdl=False)
            config = search.unflatten(search.flatten(request))
            source = bound.to_code(config)
            (native,) = _embedded_sources(source)
            streaming = policy == "streaming"
            assert streaming_store_rendered(source) is streaming
            if streaming:
                # A priority on an operand descriptor does not penalize the store.
                assert not streaming_store_rendered(
                    source.replace("grouped_d_tensormap", "grouped_a_tensormap")
                )
            rank = bound.env.backend.finalist_preference(
                config, lambda source=source: source
            )
            assert rank == (5 if streaming else 2)
            # The regular and cut-row loops write the same output plane.
            copies = [line for line in native.splitlines() if "cache_policy=" in line]
            if priority is None:
                assert not copies
                continue
            assert len(copies) == 2
            assert all("cute.copy(tcgen05_tma_store_atom," in line for line in copies)
            assert all(
                f"cache_policy=_cute_tma_l2_{priority}()" in line for line in copies
            )


@cpu_render
@pytest.mark.parametrize(
    "kernel",
    (_scaled_row_contraction, _shifted_row_contraction, _seeded_row_contraction),
)
def test_other_programs_keep_the_ordinary_lowering(kernel: Kernel[Any]) -> None:
    bound = _bind(kernel, _args())
    assert _proof(bound) is None
    assert bound.config_spec.cute_ragged_k_gemm_facts is None
    assert not any(
        seed.get("cute_ragged_k_gemm")
        for seed in bound.config_spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="cute_ragged_k_gemm requires a proved"):
        bound.config_spec.normalized_config(_config())


@cpu_render
def test_a_grid_that_begins_past_zero_keeps_the_ordinary_lowering() -> None:
    """The proof compares each grid axis's extent with the output's, and
    the kernel numbers its tiles from zero: a grid of the output's extent
    that begins at row 256 is not the program."""
    bound = _bind(_late_row_contraction, _args())
    assert _proof(bound) is None
    assert bound.config_spec.cute_ragged_k_gemm_facts is None


@cpu_render
def test_a_config_with_compile_options_renders() -> None:
    """The launch call names its compile options behind the block
    (``cute_compiler_pipeline="opt2"`` is one the search samples), and the
    rowless tiles' check reads the block's tuple alone."""
    code = _bind(_row_contraction, _args()).to_code(
        _config(cute_compiler_pipeline="opt2")
    )
    (native,) = _embedded_sources(code)
    assert "cute_compile_options=" in native
    assert f"block=(32, {ragged_k_gemm_codegen._SPARE_WARP + 1}, 1), " in native


@cpu_render
def test_a_print_beside_the_contraction_keeps_the_ordinary_lowering() -> None:
    """The proof owns every call of the kernel's two graphs. A statement
    beside the contraction that is not the program's leaves no proved
    program. Here it is a device print of the group's start, a value the
    source loads anyway, so the print is the one statement the kernel has
    more than the natural source: the binding is offered nothing of the
    lowering, its seeds are the natural source's without the lowering's,
    and its default is the natural source's default with the print of the
    value it loaded."""
    bound = _bind(_printed_row_contraction, _args())
    spec = bound.config_spec
    assert _proof(bound) is None
    assert spec.cute_ragged_k_gemm_facts is None
    assert spec.cute_ragged_k_gemm_refusal is None
    natural = _bind(_row_contraction, _args()).config_spec
    assert [seed.config for seed in spec.compiler_seed_configs] == [
        seed.config
        for seed in natural.compiler_seed_configs
        if not seed.get("cute_ragged_k_gemm")
    ]
    with pytest.raises(InvalidConfig, match="cute_ragged_k_gemm requires a proved"):
        spec.normalized_config(_config())
    code = bound.to_code(spec.default_config())
    assert "tcgen05" not in code

    def statements(code: str) -> list[str]:
        """The statements of a rendered module: no comment (the source
        lines), no docstring."""
        return [
            line
            for line in code.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "'"))
        ]

    printed = statements(code.replace("_printed_row_contraction", "_row_contraction"))
    loaded = [
        index
        for index, line in enumerate(printed)
        if line.startswith("    start = (offsets.iterator + ") and ".load()" in line
    ]
    (print_at,) = [
        index
        for index, line in enumerate(printed)
        if line == "    cute.printf('start {}', start)"
    ]
    assert len(loaded) == 1 and loaded[0] < print_at
    del printed[print_at]
    assert printed == statements(_rendered_ordinary())


@cpu_render
def test_grid_axis_bounded_on_the_device_keeps_the_ordinary_lowering() -> None:
    """An ``hl.tile`` bound read on the device leaves its axis without a
    static size: the proof declines, and the kernel binds and renders as it
    does without the lowering."""
    lhs, rhs, offsets, out = _args()
    bound = _bind(
        _bounded_row_contraction,
        (lhs, rhs, offsets, torch.tensor([M], dtype=torch.int64), out),
    )
    assert _proof(bound) is None
    spec = bound.config_spec
    assert spec.cute_ragged_k_gemm_facts is None
    assert not any(
        seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
    )
    assert "tcgen05" not in bound.to_code(spec.default_config())


@cpu_render
def test_operand_layouts_outside_the_proof_are_declined() -> None:
    lhs, rhs, offsets, out = _args()
    declined = {
        # The feature axis must be contiguous (rows that are not a whole
        # number of 16-byte TensorMap units apart are refused by name:
        # ``test_a_tensor_off_the_tensormap_boundaries_is_offered_nothing``).
        "strided features": (torch.empty((ROWS, 2 * M), dtype=lhs.dtype)[:, ::2], rhs),
        "fp32 operands": (lhs.float(), rhs.float()),
        # A descriptor has no empty axis, and a matrix of one row is read
        # for every row in front of it
        # (``test_a_one_row_matrix_keeps_the_ordinary_lowering``).
        "no left rows": (lhs[:0], rhs),
        "no right rows": (lhs, rhs[:0]),
        "one left row": (lhs[:1], rhs),
        "one right row": (lhs, rhs[:1]),
    }
    for name, (a, b) in declined.items():
        bound = _bind(_row_contraction, (a, b, offsets, out.to(a.dtype)))
        assert _proof(bound) is None, name
    assert _proof(_bind(_row_contraction, _args(out_dtype=torch.float32))) is None
    assert _proof(_bind(_row_contraction, _args(offsets_dtype=torch.int32)))
    assert _proof(_bind(_row_contraction, _args(dtype=torch.float16)))
    # A proved program without a whole 256-column tile has no schedule: the
    # knob is not offered, and asking for it names the tiles.
    ragged = _bind(_row_contraction, _args(n=N + 128))
    assert _proof(ragged) is not None
    assert ragged.config_spec.cute_ragged_k_gemm_facts is None
    with pytest.raises(InvalidConfig, match="divides into the lowering's"):
        ragged.config_spec.normalized_config(_config())


@cpu_render
def test_integer_widths_follow_the_offsets_and_the_index_type() -> None:
    """A group's rows are taken in 64 bits whatever the offsets' type (from
    a start and a count narrowed to the index type, as the source's are:
    ``test_a_groups_start_and_count_are_narrowed_where_the_source_``
    ``narrows_them``), and the worklist keeps a group's first row and the
    row behind its last in the offsets' type. 32-bit offsets (the common
    form of an expert layout) and a 64-bit index type each render; 32-bit
    offsets under a 64-bit index type are a form the worklist lowering has
    no schedule for, so the proof declines them."""
    native = _rendered_offsets32()
    i32, i64 = "cutlass.Int32", "cutlass.Int64"
    start, count = "tcgen05_grouped_raw_start", "tcgen05_grouped_raw_extent"
    low, high = "ragged_k_rows_low", "ragged_k_rows_high"
    ahead, first, last = (
        "ragged_k_rows_ahead",
        "ragged_k_rows_first",
        "ragged_k_rows_last",
    )

    def kept(layout: str) -> str:
        """The two values the worklist keeps, in the offsets' type."""
        return (
            f"        tcgen05_grouped_visible_start = {layout}({first})\n"
            f"        tcgen05_grouped_visible_end = {layout}({last})\n"
        )

    # Under the 32-bit index type the source's rows are a run around the
    # 2**32 values of that type (``start + r.index`` wraps). Per operand, on
    # its grid: the group's first row counted forward from the operand's
    # first row around the type, the rows it has ahead of the operand where
    # it starts outside it, the rows of it the operand holds, and the
    # source's row of the first of them and of the row behind the last
    # (``high`` and ``low`` for an operand that holds none). The group's
    # rows run from the lower first row to the higher last one
    # (``test_a_groups_rows_are_its_run_among_the_rows_some_operand_holds``).
    turn = f"{i64}({1 << 32})"

    def held(operand: str) -> str:
        lead, rows = f"ragged_k_{operand}_lead", f"ragged_k_{operand}_rows"
        shift, gap, before, row, held_rows, begin, end = (
            f"ragged_k_rows_{operand}_{name}"
            for name in ("shift", "gap", "ahead", "row", "count", "first", "last")
        )
        return (
            f"        {shift} = {i64}({start}) + {lead}\n"
            f"        {gap} = {shift} + {turn} if {shift} < {i64}(0) else {shift}\n"
            f"        {before} = min({turn} - {gap}, {i64}({count})) "
            f"if {gap} >= {rows} else {i64}(0)\n"
            f"        {row} = {gap} if {gap} < {rows} else {i64}(0)\n"
            f"        {held_rows} = min({i64}({count}) - {before}, {rows} - {row})\n"
            f"        {begin} = {row} - {lead} if {held_rows} > {i64}(0) else {high}\n"
            f"        {end} = {row} - {lead} + {held_rows} "
            f"if {held_rows} > {i64}(0) else {low}\n"
        )

    run = (
        held("a")
        + held("weight")
        + f"        {first} = min(ragged_k_rows_a_first, ragged_k_rows_weight_first)\n"
        f"        {last} = max(max(ragged_k_rows_a_last, ragged_k_rows_weight_last), "
        f"{first})\n"
    )
    assert run + kept(i32) in native
    assert run + kept(i64) in _rendered()[1]
    # Under a 64-bit index type the rows are 64-bit and both operands are
    # matrices from row 0, so the rows some operand holds are [low, high)
    # whole: the rows in front of ``low`` come off the count first, and
    # nothing leaves the type (``0 - start`` cannot leave it from the type's
    # lowest value but one).
    assert (
        f"        {ahead} = min(max({low} - max({start}, {i64}({-(2**63 - 1)})), "
        f"{i64}(0)), {count})\n"
        f"        {first} = min(max({start}, {low}), {high})\n"
        f"        {last} = {first} + min({i64}({count}) - {ahead}, {high} - {first})\n"
        + kept(i64)
    ) in _rendered_index64()
    # Nothing else of the kernel follows the offsets' type: the lines that
    # differ are the worklist's interval arithmetic and its scaffolding, and
    # the launch plan, which names the layout's integer type for the
    # launcher (``device_layout_dtype``).
    differing = set(native.splitlines()) ^ set(_rendered()[1].splitlines())
    assert all(
        "tcgen05_grouped_raw_" in line
        or "tcgen05_grouped_visible_" in line
        or "_helion_cute_wrapper_plans = " in line
        or line.strip() == "pass"
        or line.strip().startswith("v_")
        for line in differing
    ), differing
    assert "'device_layout_dtype': 'torch.int32'" in native
    assert "'device_layout_dtype': 'torch.int64'" in _rendered()[1]
    # The kernel's index type: the base of a group's output plane. The
    # operands' descriptors start at an operand's first row and add no row
    # start.
    wide = _rendered_index64()
    assert (
        f"tcgen05_grouped_d_tensormap_base = out.iterator + "
        f"{i64}(tcgen05_grouped_metadata_idx * {i32}({M})) * "
        f"{i64}(out.layout.stride[0])\n" in wide
    )
    narrow = _rendered()[1]
    assert f"out.iterator + {i32}(tcgen05_grouped_metadata_idx * {i32}({M}))" in narrow
    for kernel in (wide, narrow):
        assert (
            "tcgen05_grouped_tensormap_a_base = weight.iterator + ragged_k_weight_first\n"
            in kernel
        )
        assert (
            "tcgen05_grouped_tensormap_b_base = a.iterator + ragged_k_a_first\n"
            in kernel
        )
        assert "tcgen05_grouped_global_m_start) * " not in kernel
    mixed = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    assert _proof(_bind(mixed, _args())) is not None
    declined = _bind(mixed, _args(offsets_dtype=torch.int32))
    assert _proof(declined) is None
    assert declined.config_spec.cute_ragged_k_gemm_facts is None


@cpu_render
def test_flat_buffer_window_is_proved() -> None:
    bound = _bind(_window_row_contraction, _window_args())
    proof = _proof(bound)
    assert proof is not None and proof.lhs_window is None
    window = proof.rhs_window
    assert window is not None
    assert (window.field_expression, window.index) == ("position", 0)
    assert (window.divisor, window.scale) == (16, 8)
    assert (window.pitch, window.elements) == (N, BUFFER_ROWS * N)
    # Each operand's own rows: no operand's extent takes a row out of a
    # group. The seeds take a binding's K from the matrix's.
    assert (proof.rhs_expression, proof.rows) == ("buffer", ROWS)
    assert (proof.lhs_rows, proof.rhs_rows) == (ROWS, BUFFER_ROWS)
    assert window.rows(N) == BUFFER_ROWS
    assert bound.config_spec.cute_ragged_k_gemm_facts is not None
    short = _proof(_bind(_window_row_contraction, _window_args(elements=40 * N + 9)))
    assert short is not None and short.rhs_window is not None
    assert (short.rows, short.rhs_window.rows(N)) == (ROWS, 40)
    assert _proof(
        _bind(_window_row_contraction, _window_args(position_dtype=torch.int32))
    )
    # The position is loaded at the vector's own stride: every other element
    # of a vector is one.
    lhs, buffer, position, offsets, out = _window_args()
    spaced = torch.zeros(2, dtype=position.dtype)[::2]
    assert spaced.shape == position.shape and spaced.stride() == (2,)
    assert _proof(_bind(_window_row_contraction, (lhs, buffer, spaced, offsets, out)))
    # Padded rows on the left, at a position counted in 16-byte units.
    left = _proof(_bind(_left_window_contraction, _left_window_args()))
    assert left is not None and left.rhs_window is None
    assert left.lhs_window is not None
    assert (left.lhs_window.index, left.lhs_window.divisor) == (1, 1)
    assert (left.lhs_window.scale, left.lhs_window.pitch) == (8, LEFT_PITCH)
    assert (left.lhs_expression, left.rows) == ("left", ROWS)
    # A row is its features: the last one need not fill its pitch, so the
    # buffer holds the matrix's rows without the last row's padding, and two
    # rows from one pitch and the features of the next. The descriptor of a
    # buffer starts at a 16-byte unit of the buffer's first row that device
    # data chooses, and holds a row from there: the smallest buffer has a
    # whole row behind the last such unit, ``pitch - 8`` elements in, and
    # one element less keeps the ordinary lowering.
    assert LEFT_ELEMENTS < ROWS * LEFT_PITCH
    assert left.lhs_window.rows(M) == ROWS
    for elements, rows in (
        (LEFT_PITCH + M, 2),
        (LEFT_PITCH + M - 1, 1),
        (LEFT_PITCH - 8 + M, 1),
        (LEFT_PITCH - 8 + M - 1, None),
        (M, None),
    ):
        held = _proof(
            _bind(_left_window_contraction, _left_window_args(elements=elements))
        )
        if rows is None:
            assert held is None, elements
            continue
        assert held is not None and held.lhs_window is not None
        assert held.lhs_window.rows(M) == rows, elements
    # A position that is not in whole TensorMap units keeps the ordinary
    # lowering, as does a buffer that is not the operands' dtype or holds no
    # row behind every unit of its first one.
    element = _bind(_element_window_contraction, _window_args())
    assert _proof(element) is None
    assert element.config_spec.cute_ragged_k_gemm_facts is None
    assert _proof(
        _bind(_window_row_contraction, (lhs, buffer[: 2 * N - 8], *_window_args()[2:]))
    )
    for bad in (
        (lhs, buffer.float(), position, offsets, out),
        (lhs, buffer, position.float(), offsets, out),
        (lhs, buffer[: N - 1], position, offsets, out),
        (lhs, buffer[: 2 * N - 9], position, offsets, out),
    ):
        assert _proof(_bind(_window_row_contraction, bad)) is None
    # One operand at most is a window: with both operands in flat buffers
    # the ordinary lowering keeps the program.
    both = _bind(
        _two_window_contraction,
        (
            torch.empty(LEFT_ELEMENTS, dtype=buffer.dtype),
            buffer,
            torch.zeros(2, dtype=torch.int32),
            offsets,
            out,
        ),
    )
    assert _proof(both) is None
    assert both.config_spec.cute_ragged_k_gemm_facts is None


@cpu_render
def test_flat_buffers_offer_the_ragged_lowering_to_search_and_aot() -> None:
    """A flat buffer can use the same stored config at any device position."""

    def offered(bound: BoundKernel) -> tuple[bool, bool, bool]:
        spec = bound.config_spec
        seeds = any(
            seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
        )
        coverage = any(
            group.key == "cute_ragged_k_gemm" for group in spec.compiler_coverage_groups
        )
        fields = set(spec._flat_fields()) >= RAGGED_K_CONFIG_KEYS
        assert not RAGGED_K_CONFIG_KEYS & set(spec._flat_fields()) or fields
        return seeds, coverage, fields

    lhs, buffer, position, offsets, out = _window_args()
    for source, args, cut in (
        (_window_row_contraction, (lhs, buffer, position, offsets, out), True),
        (_left_window_contraction, _left_window_args(), True),
        (
            _whole_row_window_contraction,
            (lhs, buffer[: 40 * N + 9], position, offsets, out),
            True,
        ),
        (_whole_row_window_contraction, (lhs, buffer, position, offsets, out), False),
        (
            _whole_row_window_contraction,
            (lhs, buffer[: 40 * N], position, offsets, out),
            False,
        ),
    ):
        bound = _bind(source, args)
        proof = _proof(bound)
        assert proof is not None and window_can_cut_a_row(proof) is cut
        assert offered(bound) == (True, True, True)
        named = bound.config_spec.normalized_config(_config())
        code = bound.to_code(named)
        assert "_helion_cute_ragged_k_gemm" in code
        assert ("_ragged_k.accumulate_edges(" in code) is cut
        assert _aot_cache(bound, "evaluate")._tuner_may_apply(named)
        assert _aot_measured(bound, [named]) == [named]
        assert [dict(config) for config in _aot_exports(bound, args, named)] == [
            dict(named)
        ] * 2
        assert _aot_collect_hit(bound, named) is named
    assert proof.rhs_window is not None
    # Each condition alone, on the last proof's window (N features): the
    # position's scale, the wrap (rows 520 elements apart at a position in
    # rows, in a buffer of whole rows) and the buffer's end.
    window = proof.rhs_window
    for changed, cuts in (
        ({}, False),
        ({"scale": 8}, True),
        ({"scale": 520, "pitch": 520, "elements": 40 * 520}, True),
        ({"elements": 40 * N + 9}, True),
        # In the padding behind a row's features.
        ({"scale": 2 * N, "pitch": 2 * N, "elements": 39 * 2 * N + N + 9}, False),
        # The test is conservative: at a position counted in rows' halves
        # every row starts at a multiple of N and ends inside the buffer.
        ({"scale": N, "pitch": 2 * N, "elements": 40 * 2 * N}, True),
    ):
        moved = dataclasses.replace(
            proof, rhs_window=dataclasses.replace(window, **changed)
        )
        assert window_can_cut_a_row(moved) is cuts, changed
    # The matrices' form has no buffer to cut.
    assert offered(_bind(_row_contraction, _args())) == (True, True, True)


@cpu_render
def test_window_rows_stay_inside_the_index_type() -> None:
    """The source's rows are tile indices: ``start + r.index`` has the
    kernel's index type whatever the offsets' type is, and so has a row's
    product with the window's pitch, which wraps where 32 bits do not hold
    it. The kernel reads a row the buffer holds at the 64-bit position of
    its elements, the source's while 32 bits hold that position; a row of
    the matrix that the buffer does not hold must not wrap back into the
    buffer, so the proof holds only while 32 bits hold the product of every
    row the matrix operand has."""
    _lhs, rhs, offsets, out = _args()
    # The smallest buffer at that pitch that holds a row, and the device's
    # fetch window, behind every unit of its first row (128 MiB of address
    # space, never touched).
    left = torch.empty((1 << 26) + (1 << 16), dtype=rhs.dtype)
    position = torch.zeros(2, dtype=torch.int32)
    assert ROWS * (1 << 26) >= 1 << 31
    # torch's own promotion, for 64-bit offsets and 32-bit tile indices: row
    # 64 at this pitch is element 2**32, which 32 bits wrap to zero.
    assert offsets.dtype == torch.int64
    row = torch.tensor(64, dtype=offsets.dtype) + torch.arange(2, dtype=torch.int32)
    product = row[:, None] * (1 << 26)
    assert row.dtype == product.dtype == torch.int32
    assert product.flatten().tolist() == [0, 1 << 26]
    for narrow in (offsets, offsets.int()):
        declined = _bind(_far_rows_contraction, (left, rhs, position, narrow, out))
        assert _proof(declined) is None
        assert declined.config_spec.cute_ragged_k_gemm_facts is None
    # The rendered windows' rows are far inside 32 bits under either type
    # of the offsets.
    assert _proof(
        _bind(
            _left_window_contraction,
            (*_left_window_args()[:3], offsets.int(), out),
        )
    )
    # The rows a buffer holds behind the matrix's rows are rows of a group
    # too, and each lies at a 32-bit position: a buffer of 2**31 elements
    # has no 32-bit index type. A fixed one is refused at bind, and the
    # automatic one is 64-bit, where a window keeps the ordinary lowering.
    # (4 GiB of address space, never touched.)
    assert _proof(_bind(_window_row_contraction, _window_args(elements=(1 << 31) - 8)))
    big = _window_args(elements=1 << 31)
    with pytest.raises(InputTensorNumelExceedsIndexType):
        _bind(_window_row_contraction, big)
    automatic = helion.kernel(
        _window_row_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=None,
    )
    wide = _bind(automatic, big)
    assert wide.env.index_dtype == torch.int64
    assert _proof(wide) is None


@cpu_render
def test_operands_are_read_on_their_grids() -> None:
    """One rule for every operand, a matrix as a flat buffer: its grid of
    rows once per CTA, the rows some operand holds, and for every tile the
    descriptor's last row and the tile's row coordinate on the grid."""
    start, k = "tcgen05_grouped_global_m_start", "tcgen05_grouped_problem_k"
    i32, i64 = "cutlass.Int32", "cutlass.Int64"
    native = _rendered()[1]
    # Two matrices: no row lies in front of the source's row 0, a descriptor
    # starts at the matrix's first element, and the matrix holds its rows.
    # The rows some operand holds are the first of the operands' rows to the
    # last.
    hull = (
        f"    ragged_k_rows_low = min({i64}(0) - ragged_k_a_lead, "
        f"{i64}(0) - ragged_k_weight_lead)\n"
        "    ragged_k_rows_high = max(ragged_k_a_rows - ragged_k_a_lead, "
        "ragged_k_weight_rows - ragged_k_weight_lead)\n"
        "    tcgen05_grouped_metadata_thread_idx = cute.arch.thread_idx()\n"
    )
    assert (
        "".join(
            f"    {name}_lead = {i64}(0)\n"
            f"    {name}_first = {i64}(0)\n"
            f"    {name}_rows = {i64}({ROWS})\n"
            f"    {name}_skew = {i32}({name}_lead)\n"
            for name in ("ragged_k_a", "ragged_k_weight")
        )
        + hull
        in native
    )
    for kernel in (
        native,
        _rendered_windows(left=False)[1],
        _rendered_windows(left=True)[1],
    ):
        # Every tile of the TMA warp, for both operands: the grid's row
        # behind the group's last row and the tile's row coordinate, the
        # grid's row of the group's first row. A group that ends in front of
        # the operand has no row on the grid: its coordinates start behind
        # the one row its descriptor keeps.
        assert (
            "".join(
                f"            {name}_end = {start} + {k} + {name}_skew\n"
                f"            {name}_row = {start} + {name}_skew if {name}_end > "
                f"{i32}(0) else {i32}(1)\n"
                for name in ("ragged_k_a", "ragged_k_weight")
            )
            + "            tcgen05_grouped_tensormap_group_changed = "
            in kernel
        )
        for operand, tensormap, extent in (
            ("a", "b", "tcgen05_grouped_problem_m"),
            ("weight", "a", "tcgen05_grouped_problem_n"),
        ):
            name = f"ragged_k_{operand}"
            # Once per group the descriptor: from ``first``, the grid's rows
            # in front of the group's last row, at least one and at most the
            # operand's.
            assert (
                f"                tcgen05_grouped_tensormap_{tensormap}_base = "
                f"{operand}.iterator + {name}_first\n" in kernel
            )
            assert (
                f"cute.make_layout(({extent}, min(max({name}_end, {i32}(1)), "
                f"{i32}({name}_rows))), stride=(" in kernel
            )
            assert (
                f"g{tensormap.upper()}_tma = cute.local_tile(cute.domain_offset("
                f"(0, {name}_row), tma_tensor_{tensormap}), (256, 64), " in kernel
            )
    code, native = _rendered_windows(left=False)
    # The buffer and its position tensor are launched as they are.
    assert (
        "_helion_ragged_k_native._ragged_k_grouped_gemm(lhs, buffer, offsets, "
        f"out.view({GROUPS * M}, {N}), position, _launcher=_launcher)" in code
    )
    field = "ragged_k_weight_field"
    assert (
        f"def _helion__window_row_contraction(offsets, a, weight, out, {field}, "
        in native
    )
    assert f", offsets, a, weight, out, {field}, block=" in native
    # Every CTA loads the position beside the group metadata and computes the
    # source's base from it. The base lays the source's rows on the buffer:
    # the buffer's rows in front of the source's row 0 (``lead``, below zero
    # where row 0 lies in front of the buffer), the element of the buffer's
    # first row the descriptors start at (``first``), the rows the buffer
    # holds whole from there (``rows``), and ``lead`` as a tile's 32-bit row
    # coordinate takes it (``skew``: a 32-bit base lies fewer rows away than
    # 32 bits count).
    loaded = (
        f"{i64}(({field}.iterator + {i64}(0) * {i64}({field}.layout.stride[0])).load())"
    )
    name = "ragged_k_weight"
    elements = BUFFER_ROWS * N
    # The position vector is 64-bit: the base is computed in 64 bits, as the
    # source computes it, and then keeps its low 32 bits, as it does where
    # the source adds it to the 32-bit row term.
    assert (
        f"    ragged_k_a_skew = {i32}(ragged_k_a_lead)\n"
        f"    {name}_origin = {i64}({i32}({loaded} // {i64}(16) * {i64}(8)))\n"
        f"    {name}_lead = {i64}({i32}({name}_origin) // {i32}({N}))\n"
        f"    {name}_first = {i64}({i32}({name}_origin) - {i32}({name}_lead) * {i32}({N}))\n"
        f"    {name}_rows = {i64}(({i32}({elements - N}) - {i32}({name}_first)) // {i32}({N}) "
        f"+ {i32}(1))\n"
        f"    {name}_skew = {i32}({name}_lead)\n"
    ) in native
    assert native.index("cute.arch.griddepcontrol_wait()") < native.index(
        f"{name}_origin"
    )
    assert (
        f"{i32}({name}_rows))), stride=({i32}(1), {i32}({N})))" in native
        and f"{i32}(ragged_k_a_rows))), stride=(a.layout.stride[1], "
        "a.layout.stride[0]))"
        in native
    )
    assert "_ragged_k.accumulate_edges(" in native
    assert "_ragged_k.accumulate_edges(" not in _rendered()[1]
    grouped, operands, _store, _guard = wrapper_plans(native)
    assert grouped["ragged_k_rhs_window"] == (4, 0, N, elements, "torch.int64")
    assert "ragged_k_lhs_window" not in grouped
    assert operands["lhs_tma_flat"] == (N, BUFFER_ROWS, N)
    assert "lhs_tma_order" not in operands and "rhs_tma_flat" not in operands
    assert operands["rhs_tma_order"] == (1, 0)
    # The left operand in a buffer of padded rows.
    code, native = _rendered_windows(left=True)
    assert (
        "_ragged_k_grouped_gemm(left, rhs, offsets, "
        f"out.view({GROUPS * M}, {N}), position, _launcher=_launcher)" in code
    )
    assert "out, ragged_k_a_field, " in native
    # The position vector is 32-bit: the base is computed in 32 bits, as the
    # source computes it, and widened. The rows the buffer holds whole are
    # counted to the element its last row may start at (the buffer is not a
    # whole number of 16-byte units).
    assert (
        f"    ragged_k_a_origin = {i64}({i32}((ragged_k_a_field.iterator + {i64}(1) "
        f"* {i64}(ragged_k_a_field.layout.stride[0])).load()) // {i32}(1) * "
        f"{i32}(8))\n"
        f"    ragged_k_a_lead = {i64}({i32}(ragged_k_a_origin) // {i32}({LEFT_PITCH}))\n"
        f"    ragged_k_a_first = {i64}({i32}(ragged_k_a_origin) - {i32}(ragged_k_a_lead) * "
        f"{i32}({LEFT_PITCH}))\n"
        f"    ragged_k_a_rows = {i64}(({i32}({LEFT_ELEMENTS - M}) - {i32}(ragged_k_a_first)) // "
        f"{i32}({LEFT_PITCH}) + {i32}(1))\n"
        f"    ragged_k_a_skew = {i32}(ragged_k_a_lead)\n" in native
    )
    assert (LEFT_ELEMENTS - M) % 8
    assert (
        f"{i32}(ragged_k_a_rows))), stride=({i32}(1), {i32}({LEFT_PITCH})))" in native
    )
    grouped, operands, _store, _guard = wrapper_plans(native)
    assert grouped["ragged_k_lhs_window"] == (
        4,
        1,
        LEFT_PITCH,
        LEFT_ELEMENTS,
        "torch.int32",
    )
    assert "ragged_k_rhs_window" not in grouped
    assert operands["rhs_tma_flat"] == (M, ROWS, LEFT_PITCH)
    assert "rhs_tma_order" not in operands and "lhs_tma_flat" not in operands
    assert operands["lhs_tma_order"] == (1, 0)


def _source_elements(left: bool, position: int, start: int, k: int) -> torch.Tensor:
    """The elements the source reads for ``k`` rows of a group that starts at
    row ``start``: the index expression of ``_window_row_contraction`` or of
    ``_left_window_contraction`` itself, run by torch on tensors of the
    types the rendered kernels were bound with (the position vector's,
    64-bit offsets, the default 32-bit tile indices). torch promotes and
    wraps here as it does in the source: a value without dimensions takes
    the type of the tile index it is added to."""
    offsets = torch.tensor([start, start + k], dtype=torch.int64)
    row = offsets[0] + torch.arange(k, dtype=torch.int32)
    if left:
        field = torch.tensor([0, position], dtype=torch.int32)
        base = field[1] * 8
        m_index = torch.arange(M, dtype=torch.int32)
        return base + row[:, None] * LEFT_PITCH + m_index[None, :]
    field = torch.tensor([position], dtype=torch.int64)
    base = (field[0] // 16) * 8
    n_index = torch.arange(N, dtype=torch.int32)
    return base + row[:, None] * N + n_index[None, :]


# The 28 windows exercise both operands, a signed or wrapped position,
# strided or contiguous rows, and the first and last partial rows. Check
# the descriptor's whole rows separately from the epilogue's edge rows.
@cpu_render
@pytest.mark.parametrize(
    ("left", "position", "start", "k", "kept"),
    [
        # The right operand: rows of N elements at (position[0] // 16) * 8.
        (False, 0, 0, BUFFER_ROWS, None),
        (False, 16 * 101 + 9, 5, 10, None),
        # A position below zero rounds toward negative infinity: 16 bytes
        # before the buffer is 8 elements, 200 bytes 104 (not 96).
        (False, -16, 1, 1, None),
        (False, -200, 1, BUFFER_ROWS - 1, None),
        # Rows 16 to 96, more than the buffer holds from element zero.
        (False, -32 * N, 16, BUFFER_ROWS, None),
        # The group's last row ends with the buffer.
        (False, 2 * (BUFFER_ROWS - 43) * N, 3, 40, None),
        # A group that runs past the buffer's end reads the rows in front of
        # it, at their own elements: of rows 79 and 80 the first (the second
        # is zeros, as in the ordinary lowering), of rows 70 to 95 ten.
        (False, 0, BUFFER_ROWS - 1, 2, (0, 1)),
        (False, 0, BUFFER_ROWS - 10, 26, (0, 10)),
        # A group that starts in front of the buffer reads the rows behind
        # the buffer's first element: from 512 bytes (one row) before it, of
        # rows 0 and 1 the second; of every row of the matrices the 80 from
        # row 1. One that ends in front of the buffer reads none.
        (False, -2 * N, 0, 2, (1, 1)),
        (False, -2 * N, 0, ROWS, (1, BUFFER_ROWS)),
        (False, -10 * N, 0, 3, (0, 0)),
        # Row 79 ends eight elements past the buffer. TMA supplies its
        # zeros and the edge calculation reads its first 248 features.
        (False, 16, BUFFER_ROWS - 2, 2, (0, 1)),
        (False, 16, BUFFER_ROWS - 1, 1, (0, 0)),
        # Far outside on either side: no row.
        (False, 10**9, 0, BUFFER_ROWS, (0, 0)),
        (False, 10**9, 7, 1, (0, 0)),
        (False, -(10**9), 0, 5, (0, 0)),
        # The left operand: padded rows at position[1] * 8. Every row the
        # matrix holds: the last one ends 3 elements before the buffer does,
        # without its padding. From element 8 the buffer ends inside the
        # last row: the 95 in front of it are read.
        (True, 0, 0, ROWS, None),
        (True, 0, ROWS - 1, 1, None),
        (True, 1, 0, ROWS - 1, None),
        (True, 1, 0, ROWS, (0, ROWS - 1)),
        (True, 1, ROWS - 1, 1, (0, 0)),
        (True, 10**6, 0, ROWS, (0, 0)),
        # The source multiplies the 32-bit position by 8 in 32 bits: 2**29
        # units more, or fewer, are the same elements.
        (True, 2**29, 0, 1, None),
        (True, 1 - 2**29, 0, ROWS - 1, None),
        # The source computes the 64-bit position's base in 64 bits and
        # narrows it where it meets the 32-bit row term: 2**33 bytes are
        # 2**32 elements, which are element zero there; 16 bytes less are
        # 8 elements in front of the buffer, and 2**32 bytes are 2**31
        # elements, far in front of it.
        (False, 2**33, 3, 2, None),
        (False, 2**33 + 16 * 101 + 9, 5, 10, None),
        (False, 2**33 - 16, 1, BUFFER_ROWS - 1, None),
        (False, 2**32, 0, 5, (0, 0)),
    ],
)
def test_window_statements_address_what_the_source_reads(
    left: bool, position: int, start: int, k: int, kept: tuple[int, int] | None
) -> None:
    """``kept`` gives the first complete row and count of the TMA interval.
    ``None`` means every row is complete. A present prefix or suffix is
    accumulated separately at its source element addresses."""
    native = _rendered_windows(left=left)[1]
    if left:
        operand, values = "a", (0, position)
        pitch, features, elements = LEFT_PITCH, M, LEFT_ELEMENTS
    else:
        operand, values = "weight", (position,)
        pitch, features, elements = N, N, BUFFER_ROWS * N
    source = _source_elements(left, position, start, k)
    assert source.dtype == torch.int32 and source.shape == (k, features)
    # The rows of the group the buffer holds whole, by the source's own
    # elements.
    within = ((source >= 0) & (source < elements)).all(dim=1).tolist()
    assert all(within) == (kept is None)
    skipped, count = (0, k) if kept is None else kept
    assert within == [skipped <= row < skipped + count for row in range(k)]
    offsets = (start, start + k, start + k, start + k)
    assert _group_interval(native, offsets, 0, values) == (start, k)
    matrix = {"a": "weight", "weight": "a"}[operand]
    assert _matrix_reads(native, matrix, start, k, rows=ROWS, position=values) == list(
        range(start, start + k)
    )
    read_at = _window_reads(
        native,
        operand,
        values,
        start,
        k,
        pitch=pitch,
        features=features,
        elements=elements,
    )
    # TMA reads whole rows. The epilogue handles any remaining row
    # that has even one valid feature, including the two buffer edges.
    grid = _grid(native, values)
    partial = ((source >= 0) & (source < elements)).any(dim=1).tolist()
    assert {
        row
        for row in (grid["ragged_k_head"], grid["ragged_k_tail"])
        if start <= row < start + k
    } == {start + i for i in range(k) if partial[i] and not within[i]}
    assert [element is not None for element in read_at] == within
    for row, element in enumerate(read_at):
        if element is not None:
            assert torch.equal(
                source[row].to(torch.int64),
                element + torch.arange(features, dtype=torch.int64),
            )


@cpu_render
@pytest.mark.parametrize("left", [False, True])
def test_a_window_under_a_64_bit_index_type_keeps_the_ordinary_lowering(
    left: bool,
) -> None:
    """Under a 64-bit index type the source's base and rows keep their 64
    bits: the rows a buffer holds may lie any 64-bit distance from the
    matrix's, where the kernel's 32-bit row starts name no row. A window is
    declined there at bind: the kernel is no proved program, is offered
    nothing of the lowering, is refused a config that asks for it and
    renders its ordinary lowering. The matrices' form is taken under either
    index type."""
    source, args = (
        (_left_window_contraction, _left_window_args())
        if left
        else (_window_row_contraction, _window_args())
    )
    assert _proof(_bind(source, args)) is not None
    kernel = helion.kernel(
        source.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    bound = _bind(kernel, args)
    spec = bound.config_spec
    assert _proof(bound) is None
    assert spec.cute_ragged_k_gemm_facts is None
    assert spec.cute_ragged_k_gemm_refusal is None
    assert not any(
        seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
    )
    with pytest.raises(InvalidConfig, match="cute_ragged_k_gemm requires a proved"):
        spec.normalized_config(_config())
    assert "tcgen05" not in bound.to_code(spec.default_config())


def _run_rows(start: int, count: int, bits: int, low: int, high: int) -> list[int]:
    """The rows of a run of ``count`` rows from ``start`` that lie in
    ``[low, high)``, as the source walks them in an index type of ``bits``
    bits: ``start + r.index`` wraps around the type, so the run is the rows
    up to the type's last value and then the rows from its lowest."""
    top = 1 << (bits - 1)
    assert -top <= start < top and 0 <= count < top
    head = range(start, min(start + count, top))
    tail = range(-top, start + count - 2 * top)
    rows = [
        row
        for part in (head, tail)
        for row in range(max(part.start, low), min(part.stop, high))
    ]
    # One run: the rows of at most one part.
    assert rows == list(range(rows[0], rows[0] + len(rows))) if rows else True
    return rows


@cpu_render
def test_a_groups_rows_are_its_run_among_the_rows_some_operand_holds() -> None:
    """A group's rows are the source's from the first that some operand
    holds to the last one: the run of ``count`` rows from ``start``, around
    the index type as the source's sum wraps, met with each operand's rows.
    No operand's own extent takes a row out of that run. A group that starts
    in front of the operands keeps every row from their first to its end,
    one that runs past them ends at their last, and a group whose rows wrap
    around a 32-bit index type comes back to the rows in front of row 0 that
    a buffer holds. Where the operands lie apart, a group between them has
    no row, one that reaches from an operand into the gap ends at that
    operand's last row (or starts at its first), and one that runs from one
    operand to the other keeps the rows between them. The statements of
    each form's kernel, run on integers; the expected rows are the source's,
    counted one part of the run at a time (``_run_rows``)."""
    # (the form, a buffer's position vector, the bits of the index type and
    # the first of the operands' rows to the last)
    forms = (
        ("row", (), 32, (0, ROWS)),
        ("row, 32-bit offsets", (), 32, (0, ROWS)),
        ("row, 64-bit index", (), 64, (0, ROWS)),
        # The buffer's 80 rows from element zero, and from three rows into
        # it (rows -3 to 76 of the source) and from five rows in front of it
        # (rows 5 to 84): the matrix's 96 rows either way.
        ("right window", (0,), 32, (0, ROWS)),
        ("right window", (2 * 3 * N,), 32, (-3, ROWS)),
        # Row -1 has a suffix in the flat buffer, before the matrix starts.
        ("right window", (16,), 32, (-1, ROWS)),
        ("right window", (-2 * 5 * N,), 32, (0, ROWS)),
        # A buffer far behind the matrix's rows: 200 rows in front of its
        # first element, rows 200 to 279, and no operand holds rows 96 to
        # 199.
        ("right window", (-2 * 200 * N,), 32, (0, 200 + BUFFER_ROWS)),
        ("left window", (0, 7 * LEFT_PITCH // 8), 32, (-7, ROWS)),
    )
    for form, position, bits, (low, high) in forms:
        native = _FORMS[form].native()
        grid = _grid(native, position)
        assert (grid["ragged_k_rows_low"], grid["ragged_k_rows_high"]) == (low, high)
        spans = _operand_rows(grid)
        assert (min(span[0] for span in spans), max(span[1] for span in spans)) == (
            low,
            high,
        )
        # The rows between two operands that lie apart, where there are any.
        lower, upper = sorted(spans)
        gap = (lower[1], upper[0])
        top = 1 << (bits - 1)
        narrow = _FORMS[form].offsets is torch.int32
        for start, end in (
            # Between the operands: the whole gap, inside it, into it from
            # either side, across it, and from in front of the lower operand
            # to behind the upper one (no rows where the operands meet).
            gap,
            (gap[0] + 3, gap[1] - 3),
            (gap[0] - 4, gap[0] + 9),
            (gap[1] - 9, gap[1] + 4),
            (gap[0] - 1, gap[1] + 1),
            (gap[0], gap[1] + 1),
            (gap[0] - 1, gap[1]),
            # In front of the first row: to the last row, past it, a few
            # rows, none.
            (low - 1, high),
            (low - 1, high + 1),
            (low - 5, low + 3),
            (low - 5, low - 2),
            (low - ROWS, high + ROWS),
            (-1, ROWS),
            (-5, 3),
            (-5, -2),
            # Past the last row, at it and behind it.
            (high - 6, high + 100),
            (high, high + 4),
            (high + 7, high + 9),
            (low, high),
            (0, ROWS),
            (7, 7),
            # The largest count, from 50 rows above the type's lowest value;
            # five rows from that value; and the largest count from the
            # type's last values: the run wraps around the type and comes
            # back to the rows below zero, as far as row -3 or -2.
            (50 - top, 49),
            (-top, 5 - top),
            (top - 1, 2 * top - 2),
            (top - 1, 2 * top - 1),
        ):
            count = end - start
            if count >= top:
                continue
            if narrow:
                # (32-bit offsets hold the end as it wraps)
                end = _wrapped(end)
            elif end >= 1 << 63:
                continue
            if count < 0:
                continue
            # (the run's rows between the first of the operands' rows and
            # the last, of which the kernel keeps those from the first that
            # is held to the last)
            rows = _held_run(_run_rows(start, count, bits, low, high), spans)
            assert _group_interval(native, (start, end, end, end), 0, position) == (
                rows[0]
                if rows
                else _group_interval(native, (start, end), 0, position)[0],
                len(rows),
            ), (form, position, start, end)
    # The wrapped runs above reach a buffer's rows in front of row 0: with a
    # buffer three rows in, the largest count from the type's last value
    # ends at row -3, one row of the buffer.
    native = _FORMS["right window"].native()
    top = 1 << 31
    assert _run_rows(top - 1, top - 1, 32, -3, ROWS) == [-3]
    assert _group_interval(native, (top - 1, 2 * top - 2), 0, (2 * 3 * N,)) == (-3, 1)
    # Operands that lie apart: the matrix's rows 0 to 95 and the rows 200 to
    # 279 of a buffer 200 rows behind row 0. A group of the rows between
    # them has no row, whatever its length; one that reaches into the gap
    # keeps its rows up to the matrix's last or from the buffer's first; one
    # from the matrix to the buffer keeps the 104 rows between them too.
    apart = (-2 * 200 * N,)
    for (start, end), expected in (
        ((ROWS, 200), None),
        ((ROWS + 30, 170), None),
        ((90, 150), (90, 6)),
        ((150, 210), (200, 10)),
        ((95, 201), (95, 106)),
        ((0, 200 + BUFFER_ROWS), (0, 200 + BUFFER_ROWS)),
    ):
        first_row, k = _group_interval(native, (start, end, end, end), 0, apart)
        assert (k, first_row if k else None) == (
            (expected[1], expected[0]) if expected else (0, None)
        ), (start, end)


@dataclasses.dataclass(frozen=True)
class _Cell:
    """One launch of the boundary table: the boundary it puts an operand at,
    the ends of its three groups, the rows that hold NaN, each as (operand,
    the operand's own row; 0 is the left operand and 1 the right one), and
    for a flat buffer the rows it holds in front of the source's row 0
    (``lead``; below zero where row 0 lies in front of the buffer)."""

    boundary: str
    ends: tuple[int, int, int, int]
    nan: tuple[tuple[int, int], ...] = ()
    lead: int = 0
    # The groups whose rows no operand holds, between two operands that lie
    # apart: such a group names no row of either operand. The kernel gives
    # it no row and stores zeros; so does the ordinary lowering, which masks
    # the read past the one operand to zero, beside any finite value it reads
    # in front of the other. The interpreted source reads the edge row of both
    # operands there and stores their product, which is no result of the
    # group's rows: its plane of such a group is not compared.
    between: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Table:
    """One binding of the boundary table: the source, the rows its left and
    right operands hold, and which of the two is a flat buffer (``None``:
    both are matrices)."""

    source: Kernel[Any]
    rows: tuple[int, int]
    window: int | None
    cells: tuple[_Cell, ...]

    def pitch(self, operand: int) -> int:
        """Elements from one row of ``operand`` to the next."""
        features = (M, N)[operand]
        if operand != self.window:
            return features
        return LEFT_PITCH if operand == 0 else features

    def elements(self, operand: int) -> int:
        """Elements of the flat buffer ``operand``: its rows, the last one
        without its padding. A buffer of one row holds that row behind every
        16-byte unit of it, as the bind asks: the elements behind the row
        are the beginning of a second one, which the buffer's end cuts."""
        rows, features, pitch = self.rows[operand], (M, N)[operand], self.pitch(operand)
        return (rows - 1) * pitch + features + (pitch - 8 if rows == 1 else 0)


# No operand's extent takes a row out of a group. Every operand (a left
# matrix, a right matrix, a flat buffer through a window on either side) at
# every boundary: a row in front of its row 0, a row past its extent, a group
# wholly outside it, operands of different row counts, a one-row operand and
# an empty group. Where an operand is out of bounds, the other operand's row
# there holds NaN (or, where no operand holds that row, another row of the
# group does): the source has one result then, NaN, whatever its read outside
# the operand returns (the ordinary lowering reads in front of a tensor and
# masks to zero past its end, reference mode reads the edge element), and a
# kernel that dropped the row would store a finite plane. Every other group
# of a launch reads inside both operands, past the end of an operand whose
# last element is zero, or is empty; or it lies between two operands that are
# apart and holds no row of either (``_Cell.between``).
def _matrix_cells(short: int) -> tuple[_Cell, ...]:
    """The cells of two matrices, the operand ``short`` of two rows and the
    other of four."""
    other = 1 - short
    return (
        _Cell("inside both operands", (0, 2, 2, 2)),
        # Rows -1 to 1: no operand holds the first, both hold the others.
        _Cell("a row before row 0", (-1, 2, 2, 2), ((other, 0),)),
        _Cell("a row before row 0, NaN in the short one", (-2, 1, 1, 1), ((short, 0),)),
        # Rows 0 to 3: the short operand holds the first two.
        _Cell("a row past the operand's extent", (0, 4, 4, 4), ((other, 3),)),
        _Cell("different row counts", (1, 3, 3, 3), ((other, 2),)),
        # Rows 0 and 1, then rows 2 and 3, which the short operand does not
        # hold.
        _Cell("a group wholly outside", (0, 2, 4, 4), ((other, 2),)),
        _Cell("a group wholly outside, its last row", (0, 2, 4, 4), ((other, 3),)),
        _Cell("an empty group", (0, 0, 4, 4), ((other, 3),)),
        _Cell("an empty group between", (2, 2, 3, 3), ((other, 2),)),
        # Rows 2 to 8: no operand holds a row behind row 3.
        _Cell("rows past both operands", (0, 2, 2, 9), ((other, 3),)),
    )


def _window_cells(buffer: int) -> tuple[_Cell, ...]:
    """The cells of a two-row matrix beside a flat buffer of three rows, the
    operand ``buffer``."""
    matrix = 1 - buffer
    return (
        # The buffer's rows from the source's row 0: row 2 is past the
        # matrix.
        _Cell("inside both operands", (0, 2, 2, 2)),
        _Cell("matrix: a row past its extent", (0, 3, 3, 3), ((buffer, 2),)),
        _Cell("matrix: a group wholly outside", (2, 3, 3, 3), ((buffer, 2),)),
        _Cell("matrix: an empty group between", (2, 2, 3, 3), ((buffer, 2),)),
        # One row of the buffer in front of the source's row 0: the group's
        # rows 0 and 1 are the buffer's second and third row, and row -1 its
        # first, which the matrix does not hold.
        _Cell("buffer: the rows of a position", (0, 2, 2, 2), lead=1),
        _Cell("matrix: a row before row 0", (-1, 2, 2, 2), ((buffer, 0),), lead=1),
        _Cell("matrix: a group in front of it", (-1, 0, 2, 2), ((buffer, 0),), lead=1),
        # The buffer one row behind the source's row 0: row 0 lies in front
        # of the buffer, rows 1 to 3 are the buffer's.
        _Cell("buffer: a row before its row 0", (0, 1, 1, 1), ((matrix, 0),), lead=-1),
        _Cell("buffer: rows past the matrix", (0, 4, 4, 4), ((buffer, 2),), lead=-1),
        _Cell(
            "buffer: a group behind the matrix", (1, 2, 4, 4), ((buffer, 1),), lead=-1
        ),
        # The buffer three rows in front of the source's row 0: the matrix's
        # rows are past the buffer's last row, and the buffer's rows in
        # front of the matrix.
        _Cell("buffer: a row past its extent", (0, 1, 1, 1), ((matrix, 0),), lead=3),
        _Cell("buffer: a group wholly outside", (0, 2, 2, 2), ((matrix, 1),), lead=3),
        _Cell(
            "buffer: rows in front of the matrix",
            (-3, 0, 2, 2),
            ((buffer, 1), (matrix, 0)),
            lead=3,
        ),
        # The buffer three rows behind the source's row 0: its rows are the
        # source's rows 3 to 5, the matrix's are rows 0 and 1, and no
        # operand holds row 2. A group of that row alone has no row; one
        # that reaches it from the matrix ends with the matrix's rows, one
        # that starts at it begins with the buffer's, and one from the
        # matrix to the buffer keeps it, as zeros on both sides.
        _Cell(
            "apart: a group between the operands",
            (0, 2, 3, 6),
            ((matrix, 1), (buffer, 0)),
            lead=-3,
            between=(1,),
        ),
        _Cell(
            "apart: a group that reaches between them",
            (0, 3, 3, 6),
            ((matrix, 0), (buffer, 2)),
            lead=-3,
        ),
        _Cell(
            "apart: a group that starts between them",
            (0, 2, 2, 6),
            ((matrix, 1), (buffer, 1)),
            lead=-3,
        ),
        _Cell(
            "apart: a group over both operands", (0, 0, 6, 6), ((matrix, 0),), lead=-3
        ),
    )


def _one_row_cells(buffer: int) -> tuple[_Cell, ...]:
    """The cells of a two-row matrix beside a flat buffer of one row, the
    operand ``buffer``: the descriptor view of that buffer has one row, and
    a tile's row coordinate must not be lost on it. The second row has a
    valid prefix that is read separately from the descriptor."""
    matrix = 1 - buffer
    return (
        _Cell("buffer: its one row", (0, 1, 1, 1)),
        # The second row contains a prefix, distinct from the whole first row.
        _Cell("buffer: the row behind its one row", (1, 2, 2, 2)),
        _Cell("buffer: both rows of the matrix", (0, 2, 2, 2)),
        _Cell("buffer: a row past its extent", (0, 2, 2, 2), ((matrix, 1),)),
        # The buffer's row in front of the source's row 0: rows 0 and 1 are
        # past it.
        _Cell("buffer: a position past its one row", (0, 2, 2, 2), lead=1),
        _Cell("matrix: a row before row 0", (-1, 2, 2, 2), ((buffer, 0),), lead=1),
        # The buffer one row behind the source's row 0: row 1 is its row.
        _Cell("buffer: its row at row 1", (1, 2, 2, 2), lead=-1),
        _Cell("buffer: a row before its row 0", (0, 2, 2, 2), ((matrix, 0),), lead=-1),
    )


_TABLES = {
    "left matrix": _Table(_row_contraction, (2, 4), None, _matrix_cells(0)),
    "right matrix": _Table(_row_contraction, (4, 2), None, _matrix_cells(1)),
    "right window": _Table(_window_row_contraction, (2, 3), 1, _window_cells(1)),
    "left window": _Table(_left_window_contraction, (3, 2), 0, _window_cells(0)),
    "right window, one row": _Table(
        _window_row_contraction, (2, 1), 1, _one_row_cells(1)
    ),
    "left window, one row": _Table(
        _left_window_contraction, (1, 2), 0, _one_row_cells(0)
    ),
}
# Rows of storage in front of every operand of the table, which the ordinary
# lowering reads for a row in front of the operand.
_TABLE_PAD = 3


def _table_operands(
    table: _Table, cell: _Cell, device: torch.device, front: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two operands of a cell: small integers that differ row by row
    (every product and sum is exact), NaN in the cell's rows. Each operand
    lies ``_TABLE_PAD`` rows into its storage, whose rows in front of it
    hold ``front``. A flat buffer has distinct values in its partial last
    row as well. Its final element is zero for the eager reader's clamp."""
    operands = []
    for operand, (rows, features) in enumerate(zip(table.rows, (M, N), strict=True)):
        pitch = table.pitch(operand)
        flat = operand == table.window
        elements = table.elements(operand) if flat else rows * pitch
        storage = torch.full(
            (_TABLE_PAD * pitch + elements,), float("nan"), dtype=torch.bfloat16
        )
        feature = torch.arange(features)
        for row in range(-_TABLE_PAD, rows):
            first = (_TABLE_PAD + row) * pitch
            if row < 0:
                storage[first : first + features] = front
            elif (operand, row) not in cell.nan:
                storage[first : first + features] = (
                    (row + 1) * ((feature + operand) % 5 - 2)
                ).to(storage.dtype)
        if flat and rows == 1:
            partial = storage[(_TABLE_PAD + rows) * pitch :]
            partial.copy_((3 + feature[: partial.numel()] % 7).to(storage.dtype))
            # Reference mode clamps a high index to the last element.
            partial[-1] = 0
        storage = storage.to(device)[_TABLE_PAD * pitch :]
        operands.append(storage if flat else storage.view(rows, features))
    return operands[0], operands[1]


def _table_position(table: _Table, cell: _Cell) -> tuple[int, ...]:
    """The position vector that puts ``cell.lead`` rows of the buffer in
    front of the source's row 0: bytes for the right operand's, 16-byte
    units in the second element for the left one's."""
    if table.window is None:
        return ()
    base = cell.lead * table.pitch(table.window)
    return (0, base // 8) if table.window == 0 else (2 * base,)


def _table_args(
    table: _Table, cell: _Cell, operands: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    device = operands[0].device
    out = torch.full((GROUPS, M, N), -4096, dtype=torch.bfloat16, device=device)
    offsets = torch.tensor(cell.ends, dtype=torch.int64, device=device)
    if table.window is None:
        return (*operands, offsets, out)
    position = torch.tensor(
        _table_position(table, cell),
        dtype=torch.int32 if table.window == 0 else torch.int64,
        device=device,
    )
    return (*operands, position, offsets, out)


@functools.cache
def _rendered_table(name: str) -> tuple[str, str]:
    """The kernel module of a binding of the boundary table and the code of
    its ordinary lowering (the default config's), rendered once for the
    tests that read them: the cells of a binding differ in device data."""
    table = _TABLES[name]
    plain = _table_operands(table, _Cell("", (0, 0, 0, 0)), torch.device("cpu"), 0.0)
    bound = _bind(table.source, _table_args(table, table.cells[0], plain))
    (native,) = _embedded_sources(bound.to_code(_config()))
    return native, bound.to_code(bound.config_spec.default_config())


def _table_row(
    table: _Table,
    cell: _Cell,
    operands: tuple[torch.Tensor, torch.Tensor],
    operand: int,
    row: int,
    *,
    ordinary: bool,
) -> torch.Tensor:
    """The bounded load retains each present feature and fills absent ones
    with zero, including a partial flat-buffer row. With ``ordinary`` the
    row is what the ordinary lowering loads,
    element by element: the element of the operand's storage at the index,
    in front of the operand as inside it, and zero for an index at or past
    the operand's bound (its rows, or a buffer's elements)."""
    features, pitch = (M, N)[operand], table.pitch(operand)
    tensor = operands[operand]
    flat = operand == table.window
    if flat:
        row += cell.lead
    read = torch.zeros(features, dtype=tensor.dtype, device=tensor.device)
    if ordinary:
        assert row >= -_TABLE_PAD
        bound = tensor.numel() if flat else table.rows[operand] * pitch
        # (a matrix's bound is its rows: a row at or past it is zero whole)
        live = min(max(bound - row * pitch, 0), features)
    elif flat and row >= 0:
        live = min(max(tensor.numel() - row * pitch, 0), features)
    else:
        live = features if 0 <= row < table.rows[operand] else 0
    if live:
        read[:live] = torch.as_strided(
            tensor, (live,), (1,), tensor.storage_offset() + row * pitch
        )
    return read


def _table_result(
    table: _Table,
    cell: _Cell,
    operands: tuple[torch.Tensor, torch.Tensor],
    *,
    ordinary: bool = False,
) -> torch.Tensor:
    """The three planes of a cell, every row of every group read as
    ``_table_row`` reads it."""
    out = torch.zeros((GROUPS, M, N), dtype=torch.bfloat16, device=operands[0].device)
    for group, (first, last) in enumerate(pairwise(cell.ends)):
        plane = torch.zeros((M, N), dtype=torch.float32, device=out.device)
        for row in range(first, last):
            left, right = (
                _table_row(table, cell, operands, operand, row, ordinary=ordinary)
                for operand in (0, 1)
            )
            plane += torch.outer(left.float(), right.float())
        out[group] = plane.to(out.dtype)
    return out


def _ordinary_bounds(code: str) -> dict[str, int]:
    """Per operand of the ordinary lowering's kernel, the bound of its load:
    an element is loaded at the index where the row tile's mask holds and
    the index is below the bound, and is zero otherwise. Nothing checks an
    index below zero."""
    loads = re.findall(
        r" = \((\w+)\.iterator \+ cutlass\.Int32\(cutlass\.Int32\((\w+)\)\) \* [^\n]*"
        r"\)\.load\(\) if (\w+) and cutlass\.Int32\(\2\) < (\d+) "
        r"else cutlass\.BFloat16\(0\)\n",
        code,
    )
    assert len(loads) == 2 and len({mask for *_, mask, _ in loads}) == 1, loads
    assert ">= 0" not in code and ">= cutlass.Int32(0)" not in code
    return {operand: int(bound) for operand, _, _, bound in loads}


_TORCH_MM = torch.mm


def _mm_on_cpu(
    a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    # Reference mode multiplies with ``torch.mm(a, b, out_dtype=...)``, an
    # overload torch has on CUDA only.
    if out_dtype is None:
        return _TORCH_MM(a, b)
    return _TORCH_MM(a.to(out_dtype), b.to(out_dtype))


def _stand_in_planes(
    native: str,
    table: _Table,
    cell: _Cell,
    operands: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """The three planes of a cell as the kernel computes them: the rows its
    statements name and the rows of each operand they read in place, run on
    integers, every other row as zeros (the one device fact the kernel
    relies on: a row coordinate outside a descriptor is filled with zeros).

    Asserted on the way: a group's rows run from its first row that some
    operand holds to its last, and a row an operand holds is read in
    place."""
    names = ("a", "weight")
    position = _table_position(table, cell)
    out = torch.zeros((GROUPS, M, N), dtype=torch.bfloat16, device=operands[0].device)
    grid = _grid(native, position)
    for group, (first, last) in enumerate(pairwise(cell.ends)):
        start, k = _group_interval(native, cell.ends, group, position)
        leads = [cell.lead if operand == table.window else 0 for operand in (0, 1)]
        held = [
            row
            for row in range(first, last)
            if any(
                0
                <= (row + leads[operand]) * table.pitch(operand)
                < operands[operand].numel()
                for operand in (0, 1)
            )
        ]
        if held:
            # (the rows between two operands' rows are rows of the group too)
            held = list(range(held[0], held[-1] + 1))
        assert k == len(held) and (not k or start == held[0]), (cell, group)
        rows = []
        for operand, count in enumerate(table.rows):
            features, pitch = (M, N)[operand], table.pitch(operand)
            if operand == table.window:
                read = [
                    None if element is None else element // pitch
                    for element in _window_reads(
                        native,
                        names[operand],
                        position,
                        start,
                        k,
                        pitch=pitch,
                        features=features,
                        elements=operands[operand].numel(),
                    )
                ]
            else:
                read = _matrix_reads(
                    native, names[operand], start, k, rows=count, position=position
                )
            lead = leads[operand]
            assert read == [
                row + lead if 0 <= row + lead < count else None
                for row in range(start, start + k)
            ], (cell, group, operand)
            tensor = operands[operand]
            rows.append(
                [
                    torch.zeros(features, device=tensor.device)
                    if row is None
                    else torch.as_strided(
                        tensor, (features,), (1,), tensor.storage_offset() + row * pitch
                    ).float()
                    for row in read
                ]
            )
            if operand == table.window and "ragged_k_head" in grid:
                for edge in (grid["ragged_k_head"], grid["ragged_k_tail"]):
                    if start <= edge < start + k:
                        addresses = (
                            int(grid[f"ragged_k_{names[operand]}_origin"])
                            + int(edge) * pitch
                            + torch.arange(features, device=tensor.device)
                        )
                        live = (addresses >= 0) & (addresses < tensor.numel())
                        rows[-1][int(edge) - start][live] = tensor[
                            addresses[live]
                        ].float()
        plane = torch.zeros((M, N), dtype=torch.float32, device=out.device)
        for left, right in zip(*rows, strict=True):
            plane += torch.outer(left, right)
        out[group] = plane.to(out.dtype)
    return out


@cpu_render
@pytest.mark.parametrize("name", list(_TABLES))
def test_no_operands_extent_takes_a_row_out_of_a_group(name: str) -> None:
    """The boundary table (``_TABLES``), one binding a case. For every cell
    the kernel and the ordinary lowering have the same three planes, and so
    has the interpreted source in every group but one between two operands
    that lie apart (``_Cell.between``), where its plane is not compared:

    - the kernel: its statements, run on integers (``_stand_in_planes``);
    - the ordinary lowering: its own loads, which read the operand's storage
      at the index, in front of the operand as inside it, and mask an index
      at or past the operand's bound to zero (the bounds are read from its
      rendered kernel), with two different finite values in the storage in
      front of the operands: its result is the same under both;
    - the interpreted source itself, run by reference mode.

    The kernel and the ordinary lowering are those of both device models
    with tcgen05: the binding renders the same code for a B200, the model
    of this module's renders, and for a GB300."""
    table = _TABLES[name]
    cpu = torch.device("cpu")
    native, ordinary = _rendered_table(name)
    plain = _table_operands(table, _Cell("", (0, 0, 0, 0)), cpu, 0.0)
    with _gb300():
        gb300 = _bind(table.source, _table_args(table, table.cells[0], plain))
        assert gb300.config_spec.target_device_capability == GB300.capability
        assert _embedded_sources(gb300.to_code(_config())) == [native]
        assert gb300.to_code(gb300.config_spec.default_config()) == ordinary
    # The ordinary lowering's bounds are the operands' own: a matrix's rows
    # and a buffer's elements.
    bounds = _ordinary_bounds(ordinary)
    assert sorted(bounds.values()) == sorted(
        rows if operand != table.window else table.elements(operand)
        for operand, rows in enumerate(table.rows)
    )
    # The descriptor view of a buffer holds the rows of the matrix, where
    # the buffer has them: one row beside a one-row buffer.
    if table.window is not None:
        view = wrapper_plans(native)[1][
            "rhs_tma_flat" if table.window == 0 else "lhs_tma_flat"
        ]
        assert view[1] == min(table.rows)
    interpreted = helion.kernel(
        table.source.fn,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
        index_dtype=torch.int32,
    )
    for cell in table.cells:
        operands = _table_operands(table, cell, cpu, 3.0)
        kernel = _stand_in_planes(native, table, cell, operands)
        expected = _table_result(table, cell, operands)
        torch.testing.assert_close(kernel, expected, rtol=0, atol=0, equal_nan=True)
        # The planes of the cell's boundary groups hold NaN, and no other.
        assert bool(expected.isnan().any()) == bool(cell.nan), cell
        # The ordinary lowering, under either finite value in front of its
        # operands.
        for front in (3.0, -7.0):
            others = _table_operands(table, cell, cpu, front)
            torch.testing.assert_close(
                _table_result(table, cell, others, ordinary=True),
                expected,
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda text, cell=cell: f"{cell}: {text}",
            )
        # The interpreted source: every group that names a row of an
        # operand, or none at all (``_Cell.between``).
        args = _table_args(table, cell, operands)
        with patch.object(torch, "mm", _mm_on_cpu):
            interpreted(*args)
        named = [group for group in range(GROUPS) if group not in cell.between]
        torch.testing.assert_close(
            args[-1][named],
            expected[named],
            rtol=0,
            atol=0,
            equal_nan=True,
            msg=lambda text, cell=cell: f"{cell}: {text}",
        )
        for group in cell.between:
            # The kernel's and the ordinary lowering's zeros, where the
            # interpreted source multiplies the operands' edge rows.
            assert not expected[group].any()
            assert args[-1][group].isnan().any() or args[-1][group].any()


# ``KNOWN_GAPS.md``, ``index-tensor-out-of-bounds``: row 2**24 of a buffer
# whose rows lie 256 elements apart. Its flat index is 2**32, element 0 as
# the 32-bit index type holds it.
_WRAPPED_ROW = 1 << 24
_WRAPPED_CELL = _Cell(
    "a row whose flat index wraps into the buffer",
    (_WRAPPED_ROW, _WRAPPED_ROW + 1, _WRAPPED_ROW + 1, _WRAPPED_ROW + 1),
    ((1, 0),),
)


def _check_rowless_tile_store_loops(scope: ast.AST) -> None:
    (by_group,) = (
        node
        for node in ast.walk(scope)
        if isinstance(node, ast.If)
        and "tcgen05_grouped_starts[" in ast.unparse(node.test)
        and "2147483648" in ast.unparse(node.test)
    )
    # A plain empty group must stream its entire output tile without reading
    # the wrap tag again for each 16-byte global store.
    for branch, store in (
        (by_group.body, "_ragged_k.wrapped_fragment"),
        (by_group.orelse, "cute.autovec_copy"),
    ):
        (loop,) = (statement for statement in branch if isinstance(statement, ast.For))
        assert any(
            isinstance(call, ast.Call) and ast.unparse(call.func) == store
            for call in ast.walk(loop)
        )


@cpu_render
def test_a_wrapped_flat_index_uses_the_modular_reduction() -> None:
    """A row outside the matrix can still reach a nonfinite buffer element."""
    table, cell = _TABLES["right window"], _WRAPPED_CELL
    assert (table.rows, table.pitch(1), table.elements(1)) == ((2, 3), N, 3 * N)
    cpu = torch.device("cpu")
    operands = _table_operands(table, cell, cpu, 3.0)
    assert operands[1][:N].isnan().all() and not operands[1][N:].isnan().any()
    # The binding's two kernels are the table's: the cell differs in its
    # offsets and in the buffer's first row, device data both.
    native, ordinary = _rendered_table("right window")
    # The nominal TensorMaps have no row there. The metadata must select
    # the spare warp's modular reduction for this group alone.
    assert _group_interval(native, cell.ends, 0, (0,))[1] == 0
    for start, count, wraps in (
        (cell.ends[0], 1, True),
        (0, 1, False),
        (cell.ends[-1], 0, False),
    ):
        names = _group_metadata(
            native, (start, start + count, start + count, start + count), 0, (0,)
        )
        assert bool(names["ragged_k_wrap"]) is wraps
    assert (
        "ragged_k_rowless_tag = tcgen05_grouped_starts[ragged_k_rowless_lane "
        f"% cutlass.Int32({GROUPS})]" in native
    )
    (by_vote,) = (
        node
        for node in ast.walk(ast.parse(native))
        if isinstance(node, ast.If)
        and "cute.arch.vote_any_sync" in ast.unparse(node.test)
    )
    assert isinstance(by_vote.test, ast.UnaryOp) and isinstance(
        by_vote.test.op, ast.Not
    )
    (plain_walk,) = by_vote.body
    (checked_walk,) = by_vote.orelse
    assert isinstance(plain_walk, ast.While) and isinstance(checked_walk, ast.While)
    assert "cute.autovec_copy(" in ast.unparse(plain_walk)
    assert "tcgen05_grouped_starts[" not in ast.unparse(plain_walk)
    _check_rowless_tile_store_loops(checked_walk)
    # The ordinary lowering: the row index is past the matrix's bound, its
    # rows, and the flat index is below the buffer's, its elements, once the
    # 32-bit product wrapped.
    bounds = _ordinary_bounds(ordinary)
    assert bounds == {"lhs": 2, "buffer": 3 * N}
    assert bounds["lhs"] <= _WRAPPED_ROW
    assert _wrapped(_WRAPPED_ROW * N) == 0
    assert _wrapped(_WRAPPED_ROW * N + N - 1) < bounds["buffer"]
    # The interpreted source: NaN in the group's plane, zeros in the planes
    # of the two empty groups.
    interpreted = helion.kernel(
        table.source.fn,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
        index_dtype=torch.int32,
    )
    args = _table_args(table, cell, operands)
    with patch.object(torch, "mm", _mm_on_cpu):
        interpreted(*args)
    assert args[-1][0].isnan().all() and not args[-1][1:].any()


@cpu_render
def test_a_flat_operand_with_more_than_one_warp_of_groups_checks_each_tile() -> None:
    bound = _bind(_window_row_contraction, _window_args(groups=33))
    (native,) = _embedded_sources(bound.to_code(_config()))
    assert "cute.arch.vote_any_sync(" not in native
    _check_rowless_tile_store_loops(ast.parse(native))


@cpu_render
def test_a_one_row_matrix_keeps_the_ordinary_lowering() -> None:
    """The index of a dimension of one element is no index in the ordinary
    lowering: it reads the one row of a one-row matrix for every row index
    below one, the ones below zero among them, and reference mode reads the
    edge row there. For the rows in front of such a matrix the source
    therefore has one result, of that row, which a descriptor cannot give
    (it fills a row the operand does not hold with zeros and cannot repeat
    a row). A matrix of one row is declined at bind, on either side and
    beside a flat buffer; a flat buffer of one row is taken
    (``test_no_operands_extent_takes_a_row_out_of_a_group``)."""
    lhs, rhs, offsets, out = _args()
    for a, b in ((lhs[:1], rhs), (lhs, rhs[:1]), (lhs[:1], rhs[:1])):
        bound = _bind(_row_contraction, (a, b, offsets, out))
        spec = bound.config_spec
        assert _proof(bound) is None
        assert spec.cute_ragged_k_gemm_facts is None
        assert spec.cute_ragged_k_gemm_refusal is None
        assert not any(
            seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
        )
        with pytest.raises(InvalidConfig, match="cute_ragged_k_gemm requires a proved"):
            spec.normalized_config(_config())
    # (bound above: two one-row matrices) The ordinary lowering's loads: row
    # 0 at every index below one.
    code = bound.to_code(spec.default_config())
    assert "tcgen05" not in code
    for operand in ("lhs", "rhs"):
        assert re.search(
            rf" = \({operand}\.iterator \+ cutlass\.Int32\(0\) \* "
            rf"cutlass\.Int32\({operand}\.layout\.stride\[0\]\) \+ [^\n]*\)\.load\(\) "
            r"if \w+ and cutlass\.Int32\(\w+\) < 1 else cutlass\.BFloat16\(0\)\n",
            code,
        ), operand
    # ... and the interpreted source: rows -2 to 0 of two one-row matrices
    # are three times the product of the two rows.
    left = (torch.arange(M) % 5 - 2).to(lhs.dtype)[None, :]
    right = (torch.arange(N) % 3 - 1).to(rhs.dtype)[None, :]
    starts = torch.tensor([-2, 1, 1, 1], dtype=offsets.dtype)
    planes = torch.full_like(out, -4096)
    interpreted = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
        index_dtype=torch.int32,
    )
    with patch.object(torch, "mm", _mm_on_cpu):
        interpreted(left, right, starts, planes)
    assert torch.equal(planes[0], (3 * torch.outer(left[0], right[0])).to(out.dtype))
    assert not planes[1:].any()
    # A one-row matrix beside a flat buffer, on either side.
    _lhs, buffer, position, _offsets, _out = _window_args()
    assert _proof(
        _bind(_window_row_contraction, (lhs[:2], buffer, position, offsets, out))
    )
    one = _bind(_window_row_contraction, (lhs[:1], buffer, position, offsets, out))
    assert _proof(one) is None
    left_buffer, _rhs, units, _offsets, _out = _left_window_args()
    one = _bind(_left_window_contraction, (left_buffer, rhs[:1], units, offsets, out))
    assert _proof(one) is None


@cpu_render
def test_tiles_and_depths_outside_the_schedule_fail_closed() -> None:
    bound = _bind(_row_contraction, _args())
    spec = bound.config_spec
    facts = ragged_k_facts_of(spec)
    assert facts is not None
    assert facts.block_indices == (0, 1, 2)
    assert facts.stage_limits == (((256, 256, 64), 6),)
    # A 16-bit box of 128 columns by 32 rows is 8 KiB and an operand stage
    # 32 KiB: the largest ring (four boxes of 64 rows) takes a stage.
    assert facts.epilogue_limits == (
        ((256, 256, 64), (32, 4), 6),
        ((256, 256, 64), (64, 2), 6),
        ((256, 256, 64), (64, 4), 5),
    )
    for blocks in ([128, 256, 64], [256, 128, 64], [256, 256, 32]):
        explicit = _config(block_sizes=blocks)
        with pytest.raises(InvalidConfig, match="requires one of its .* tiles"):
            bound.to_code(explicit)
        # A sampled config off the tiles keeps the ordinary lowering.
        sampled = helion.Config.from_dict(dict(explicit.config))
        spec.normalize(sampled, _fix_invalid=True)
        assert sampled["cute_ragged_k_gemm"] is False
        assert sampled.block_sizes == blocks
    with pytest.raises(InvalidConfig, match="does not fit shared memory"):
        bound.to_code(_config(cute_ragged_k_stages=7))
    deep = _config(cute_ragged_k_stages=8)
    spec.normalize(deep, _fix_invalid=True)
    assert (deep["cute_ragged_k_gemm"], deep["cute_ragged_k_stages"]) == (True, 6)
    assert not CompileEnvironment.has_current()
    with pytest.raises(InvalidConfig, match="cute_ragged_k_stages must be"):
        spec.normalized_config(_config(cute_ragged_k_stages=0))
    wide = {"cute_ragged_k_store_rows": 64, "cute_ragged_k_store_stages": 4}
    with pytest.raises(InvalidConfig, match="does not fit shared memory"):
        bound.to_code(_config(cute_ragged_k_stages=6, **wide))
    sampled = _config(cute_ragged_k_stages=6, **wide)
    spec.normalize(sampled, _fix_invalid=True)
    assert (sampled["cute_ragged_k_gemm"], sampled["cute_ragged_k_stages"]) == (True, 5)
    for key in wide:
        with pytest.raises(InvalidConfig, match=f"{key} must be one of"):
            spec.normalized_config(_config(**{key: 48}))
        repaired = _config(**{key: 48})
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired[key] in (32, 2)
    # The generator itself declines a tile the surface did not check.
    with (
        patch.object(spec, "normalize"),
        pytest.raises(BackendUnsupported, match="requires one of its tiles"),
    ):
        bound.to_code(_config(block_sizes=[128, 256, 64]))


@cpu_render
def test_pipeline_depth_counts_the_group_metadata() -> None:
    """The worklist the kernel is compiled from keeps every group's sizes and
    start in shared memory, 20 bytes a group, beside its pipelines. At 1,024
    groups they take the sixth operand stage of the default epilogue: the
    limits and the seeds say so, and the kernel renders at the depth they
    give (the worklist lowering refuses a pipeline that does not fit)."""
    groups, tile = 1024, (256, 256, 64)
    assert ragged_k_smem_bytes(tile, 6, (32, 2), groups=GROUPS, itemsize=2) <= 232448
    assert ragged_k_smem_bytes(tile, 6, (32, 2), groups=groups, itemsize=2) > 232448
    bound = _bind(_row_contraction, _args(m=256, groups=groups))
    spec = bound.config_spec
    facts = ragged_k_facts_of(spec)
    assert facts is not None
    assert facts.stage_limits == ((tile, 5),)
    assert facts.epilogue_limits == (
        (tile, (32, 4), 5),
        (tile, (64, 2), 5),
        (tile, (64, 4), 4),
    )
    assert [
        (
            seed["cute_ragged_k_stages"],
            seed.get("cute_ragged_k_store_rows", 32),
            seed.get("cute_ragged_k_store_stages", 2),
        )
        for seed in spec.compiler_seed_configs
        if seed.get("cute_ragged_k_gemm")
    ] == [(5, 32, 2), (5, 32, 4), (5, 64, 2), (4, 64, 4), (STAGES_SHORT, 64, 4)]
    with pytest.raises(InvalidConfig, match="does not fit shared memory"):
        spec.normalized_config(_config(cute_ragged_k_stages=6))
    (native,) = _embedded_sources(bound.to_code(_config()))
    assert f"cute.arch.alloc_smem(cutlass.Int32, {4 * groups}, alignment=16)" in native
    assert f"cute.arch.alloc_smem(cutlass.Int32, {groups}, alignment=16)" in native
    assert wrapper_plans(native)[1]["ab_stage_count"] == 5


@cpu_render
def test_every_initial_population_holds_the_lowering() -> None:
    args = _args()
    kernel = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        autotune_random_seed=20261126,
        index_dtype=torch.int32,
    )
    bound = _bind(kernel, args)
    (group,) = [
        group
        for group in bound.config_spec.compiler_coverage_groups
        if group.key == "cute_ragged_k_gemm"
    ]
    assert group.mechanism == "cute.ragged_k_gemm"
    assert [witness.value for witness in group.witnesses] == [True]
    profile = get_effort_profile("full").pattern_search
    assert profile is not None
    with bound.env:
        for strategy in InitialPopulationStrategy:
            search = PatternSearch(
                bound,
                args,
                initial_population=profile.initial_population,
                initial_population_strategy=strategy,
            )
            flat = search._generate_initial_population_flat()
            configs = [search.config_gen.unflatten(row) for row in flat]
            chosen = [config for config in configs if config.get("cute_ragged_k_gemm")]
            assert chosen, strategy
            # Random rows sample the knob off the lowering's tiles: they keep
            # the ordinary lowering, so every chosen row is the seeded tile.
            assert {tuple(config.block_sizes) for config in chosen} == {(256, 256, 64)}
            depths = [cast("int", config["cute_ragged_k_stages"]) for config in chosen]
            assert max(depths) == 6


@cpu_render
@pytest.mark.parametrize(
    ("operand", "rows_apart"),
    [(0, None), (1, None), (3, None), (0, M + 4), (1, N + 4)],
)
def test_a_tensor_off_the_tensormap_boundaries_is_offered_nothing(
    operand: int, rows_apart: int | None
) -> None:
    # The kernel reads its operands and stores its output through TensorMaps,
    # whose base and row stride lie on 16-byte boundaries, and no config of
    # the lowering renders for another tensor: one that starts an element
    # past a boundary, or a matrix whose rows lie 8 bytes more than a whole
    # number of 16-byte units apart. A binding of one is offered none: its
    # seeds are those of the aligned binding without the lowering's, and a
    # config that asks for the lowering is told which tensor refuses it.
    args = list(_args())
    tensor = args[operand]
    if rows_apart is None:
        args[operand] = torch.empty(tensor.numel() + 1, dtype=tensor.dtype)[1:].view(
            tensor.shape
        )
    else:
        wide = torch.empty((ROWS, rows_apart), dtype=tensor.dtype)
        args[operand] = wide[:, : tensor.shape[1]]
        assert rows_apart * tensor.element_size() % 16 == 8
    bound = _bind(_row_contraction, tuple(args))
    assert _proof(bound) is not None
    spec = bound.config_spec
    assert spec.cute_ragged_k_gemm_facts is None
    aligned = _bind(_row_contraction, _args()).config_spec
    assert any(seed.get("cute_ragged_k_gemm") for seed in aligned.compiler_seed_configs)
    assert [seed.config for seed in spec.compiler_seed_configs] == [
        seed.config
        for seed in aligned.compiler_seed_configs
        if not seed.get("cute_ragged_k_gemm")
    ]
    assert spec.default_config() == aligned.default_config()
    name = ("lhs", "rhs", "offsets", "out")[operand]
    for refuse in (spec.normalized_config, bound.to_code):
        with pytest.raises(InvalidConfig) as refused:
            refuse(_config())
        assert str(refused.value) == (
            "cute_ragged_k_gemm is refused for this per-group row contraction: "
            f"{name} has no TensorMap alignment proof: the lowering reads its "
            "operands and stores its output through descriptors, which need "
            "the base and the row stride of the bound tensor on 16-byte "
            "boundaries"
        )
    # The kernel binds, and renders without the lowering.
    assert "tcgen05" not in bound.to_code(spec.default_config())
    assert not CompileEnvironment.has_current()


@cpu_render
@pytest.mark.parametrize(("operand", "rows_apart"), [(0, M + 8), (1, N + 8)])
def test_a_matrix_of_padded_rows_on_the_tensormap_boundaries_keeps_the_seeds(
    operand: int, rows_apart: int
) -> None:
    # Rows that lie a whole number of 16-byte units apart, 8 elements more
    # than their features: the descriptors read a matrix at the row stride
    # of the launch, so the binding is offered what the binding of
    # contiguous matrices is: the same seeds, the lowering's among them,
    # the same default, and the same kernel for a config of the lowering
    # (``test_row_contraction_matches_the_reference_on_device`` launches it
    # on both matrices padded this way).
    args = list(_args())
    tensor = args[operand]
    wide = torch.empty((ROWS, rows_apart), dtype=tensor.dtype)
    args[operand] = wide[:, : tensor.shape[1]]
    assert rows_apart * tensor.element_size() % 16 == 0
    assert args[operand].stride() == (rows_apart, 1)
    bound = _bind(_row_contraction, tuple(args))
    assert _proof(bound) is not None
    spec = bound.config_spec
    assert spec.cute_ragged_k_gemm_facts is not None
    assert spec.cute_ragged_k_gemm_refusal is None
    aligned = _bind(_row_contraction, _args()).config_spec
    seeds = [seed.config for seed in spec.compiler_seed_configs]
    assert seeds == [seed.config for seed in aligned.compiler_seed_configs]
    assert any(seed.get("cute_ragged_k_gemm") for seed in seeds)
    assert spec.default_config() == aligned.default_config()
    (native,) = _embedded_sources(bound.to_code(_config()))
    assert native == _rendered()[1]
    field = ("a", "weight")[operand]
    assert f"stride=({field}.layout.stride[1], {field}.layout.stride[0]))" in native


@cpu_render
def test_a_graph_with_a_symbolic_operand_stride_refuses_the_lowering() -> None:
    # Inductor renders a bound kernel for the graph it is in, which may keep
    # the inner stride of an input symbolic (``lower_helion_kernel``). The
    # binding does not see that graph: it offers the lowering as any aligned
    # binding does, with the ordinary lowering as its default. The render of
    # a config with the lowering for a graph whose operand has such a stride
    # is refused by name, and the default renders in every graph.
    kernel = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    tensors = _args()
    for tensor in tensors:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
    named = dict(zip(kernel.signature.parameters, tensors, strict=True))
    bound = _bind(kernel, tensors)
    spec = bound.config_spec
    default = spec.default_config()
    assert not any(key.startswith("cute_ragged_k") for key in default.config)
    seed = next(
        seed for seed in spec.compiler_seed_configs if seed.get("cute_ragged_k_gemm")
    )

    def render(config: helion.Config, symbolic: tuple[str, ...]) -> str:
        return ast.unparse(
            render_inductor_ast(
                bound,
                config,
                symbolic_input_layouts=bool(symbolic),
                symbolic_strides=tensor_input_sources(
                    named, [named[name] for name in symbolic]
                ),
            )
        )

    assert "_helion_cute_ragged_k_gemm" in render(seed, ())
    for symbolic in ((), ("lhs",), ("rhs",), ("out",)):
        assert "tcgen05" not in render(default, symbolic), symbolic
        if symbolic:
            with pytest.raises(BackendUnsupported, match="TensorMap alignment"):
                render(seed, symbolic)
    # The two vectors are loaded at whatever stride a launch gives them (the
    # statements name the layout's), so a graph that keeps one symbolic
    # renders the lowering; the launch takes such a vector
    # (``test_launcher_checks_the_in_place_operands``).
    kernel = helion.kernel(
        _left_window_contraction.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    tensors = _left_window_args()
    for tensor in tensors:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
    named = dict(zip(kernel.signature.parameters, tensors, strict=True))
    bound = _bind(kernel, tensors)
    (native,) = _embedded_sources(render(_config(), ("position", "offsets")))
    for vector, index in (("ragged_k_a_field", 1), ("offsets", None)):
        at = "tcgen05_grouped_metadata_group" if index is None else index
        assert (
            f"({vector}.iterator + cutlass.Int64({at}) * "
            f"cutlass.Int64({vector}.layout.stride[0])).load()" in native
        )
    assert not CompileEnvironment.has_current()


@cpu_render
def test_launcher_checks_the_in_place_operands() -> None:
    grouped = dict(wrapper_plans(_rendered()[1])[0])
    lhs, rhs, offsets, out = _args()
    out2d = out.view(GROUPS * M, N)

    def tensor_arg(
        plan: dict[str, object], args: tuple[object, ...], key: str, operand: str
    ) -> torch.Tensor:
        return cast("torch.Tensor", args[cast("int", plan[key])])

    def shifted(tensor: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(
            torch.empty(tensor.numel() + 1, dtype=tensor.dtype)[1:],
            tuple(tensor.shape),
            tensor.stride(),
        )

    with patch(
        "helion.runtime.cute.launcher._tcgen05_grouped_dynamic_ab_tensor_arg",
        tensor_arg,
    ):
        # (the launch's check takes the kernel whose plans it reads)
        kernel = SimpleNamespace(
            _helion_cute_wrapper_plans=wrapper_plans(_rendered()[1])
        )
        check = functools.partial(
            _validate_tcgen05_grouped_dynamic_ab_tensormaps,
            kernel_plans=kernel._helion_cute_wrapper_plans,
        )
        check(grouped, (offsets, lhs, rhs, out2d))
        # More rows than the kernel was compiled for are never addressed.
        more = torch.empty((ROWS + 16, M), dtype=lhs.dtype)
        check(grouped, (offsets, more, rhs, out2d))
        # A matrix on either side of the device's fetch window (2**17
        # bytes), by its rows or by the distance of its rows, is taken: its
        # descriptors start at its first element whatever it spans.
        tall = torch.empty((ROWS + 64, M), dtype=lhs.dtype)
        spaced = torch.empty((4 * ROWS, N), dtype=rhs.dtype)[::4]
        assert spaced.shape == rhs.shape
        assert spaced.numel() * 2 < 1 << 17 <= ROWS * spaced.stride(0) * 2
        check(grouped, (offsets, tall, rhs, out2d))
        check(grouped, (offsets, lhs, spaced, out2d))
        # The plan names the rows each operand was bound with, left and
        # right: a matrix of a launch holds at least its own.
        assert grouped[RAGGED_K_PLAN_KEY] == (ROWS, ROWS)
        uneven = grouped | {RAGGED_K_PLAN_KEY: (ROWS, ROWS - 16)}
        check(uneven, (offsets, lhs, rhs[: ROWS - 16], out2d))
        with pytest.raises(BackendUnsupported, match="feature-contiguous"):
            check(uneven, (offsets, lhs[: ROWS - 16], rhs, out2d))
        for invalid in (ROWS, (ROWS,), (ROWS, 0), (ROWS, None)):
            with pytest.raises(BackendUnsupported, match="invalid ragged-K row plan"):
                check(
                    grouped | {RAGGED_K_PLAN_KEY: invalid}, (offsets, lhs, rhs, out2d)
                )
        # Rows 16 elements apart overlap; the three tensors in the other
        # 16-bit type are another kernel's.
        close = torch.empty(ROWS * 16 + M, dtype=lhs.dtype).as_strided(
            (ROWS, M), (16, 1)
        )
        half = tuple(tensor.to(torch.float16) for tensor in (lhs, rhs, out2d))
        for bad, message in (
            ((offsets, lhs[: ROWS - 1], rhs, out2d), "feature-contiguous"),
            ((offsets, lhs, rhs.float(), out2d), "feature-contiguous"),
            ((offsets, lhs, rhs[:, : N - 8], out2d), "feature-contiguous"),
            ((offsets, lhs, rhs, out2d.T), "feature-contiguous"),
            ((offsets, close, rhs, out2d), "matrices of separate rows"),
            ((offsets, *half), "element type the kernel was compiled for"),
            ((offsets, shifted(lhs), rhs, out2d), "16-byte-aligned"),
            ((offsets, lhs, shifted(rhs), out2d), "16-byte-aligned"),
            ((offsets, lhs, rhs, shifted(out2d)), "16-byte-aligned"),
        ):
            with pytest.raises(BackendUnsupported, match=message):
                check(grouped, bad)
        wide = torch.empty((ROWS, M + 4), dtype=lhs.dtype)[:, :M]
        with pytest.raises(BackendUnsupported, match="16-byte-aligned"):
            check(grouped, (offsets, wide, rhs, out2d))
        # The elements in front of the last row the kernel reads, at the
        # row stride, are counted in 32 bits, as the bind counts them: the
        # widest stride whose last product fits is taken, the next 16-byte
        # one is not.
        fitting = ((1 << 31) - 1) // ROWS // 8 * 8
        check(grouped, (offsets, _Strided(lhs, fitting), rhs, out2d))
        check(grouped, (offsets, lhs, _Strided(rhs, fitting), out2d))
        for bad in (
            (offsets, _Strided(lhs, fitting + 8), rhs, out2d),
            (offsets, lhs, _Strided(rhs, fitting + 8), out2d),
        ):
            with pytest.raises(BackendUnsupported, match="32-bit row starts"):
                check(grouped, bad)
        with pytest.raises(BackendUnsupported, match="device N,M worklist"):
            check(grouped | {"orientation": "mn"}, (offsets, lhs, rhs, out2d))
        # A flat-buffer operand: the buffer the kernel was compiled for (or
        # a longer one) and the vector its position is read from. The buffer
        # holds fewer rows than the kernel's matrix operand.
        windowed = dict(wrapper_plans(_rendered_windows(left=False)[1])[0])
        _lhs, buffer, position, _offsets, _out = _window_args()
        assert windowed[RAGGED_K_PLAN_KEY] == (ROWS, BUFFER_ROWS)
        assert buffer.numel() < ROWS * N
        check(windowed, (offsets, lhs, buffer, out2d, position))
        longer = torch.empty(buffer.numel() + 64, dtype=buffer.dtype)
        check(windowed, (offsets, lhs, longer, out2d, position))
        # The kernel computes the position in the vector's own integer type,
        # as the source does (a 32-bit product wraps, a 64-bit one does not):
        # a vector of the other width is another kernel's, and a plan that
        # does not name the type is refused.
        window_plan = cast("tuple[object, ...]", windowed["ragged_k_rhs_window"])
        assert position.dtype == torch.int64 and window_plan[4] == "torch.int64"
        with pytest.raises(BackendUnsupported, match="rank-1 int64 vector"):
            check(windowed, (offsets, lhs, buffer, out2d, position.int()))
        narrow = windowed | {"ragged_k_rhs_window": (*window_plan[:4], "torch.int32")}
        check(narrow, (offsets, lhs, buffer, out2d, position.int()))
        with pytest.raises(BackendUnsupported, match="rank-1 int32 vector"):
            check(narrow, (offsets, lhs, buffer, out2d, position))
        # The kernel loads the position at the vector's own stride: every
        # other element of a vector, or one element repeated, is taken.
        for spaced in (torch.zeros(4, dtype=torch.int64)[::2], position.expand(3)):
            assert spaced.stride() != (1,)
            check(windowed, (offsets, lhs, buffer, out2d, spaced))
        for untyped in (window_plan[:4], (*window_plan[:4], "torch.int16")):
            with pytest.raises(BackendUnsupported, match="invalid ragged-K window"):
                check(
                    windowed | {"ragged_k_rhs_window": untyped},
                    (offsets, lhs, buffer, out2d, position),
                )
        for bad, message in (
            ((offsets, lhs, rhs, out2d, position), "feature-contiguous"),
            ((offsets, lhs, buffer[:-8], out2d, position), "feature-contiguous"),
            ((offsets, lhs, longer[::2], out2d, position), "feature-contiguous"),
            ((offsets, lhs, buffer.float(), out2d, position), "feature-contiguous"),
            ((offsets, lhs, shifted(longer), out2d, position), "16-byte-aligned"),
            ((offsets, lhs, buffer, out2d, position.float()), "positioned by"),
            ((offsets, lhs, buffer, out2d, position[:0]), "positioned by"),
            ((offsets, lhs, buffer, out2d, 0), "positioned by"),
            ((offsets, lhs, buffer, out2d), "positioned by"),
        ):
            with pytest.raises(BackendUnsupported, match=message):
                check(windowed, bad)


@cpu_render
def test_a_launch_hands_the_base_offset_check_the_rows_of_its_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher holds the bases that a grouped kernel forms for its
    groups' maps to the kernel's index type
    (``_validate_tcgen05_grouped_dynamic_ab_base_offsets``), and the launch
    of a device worklist hands it the plan's last row and last group. Under
    this lowering those are the packed template's, and the kernel multiplies
    neither by a stride: the base of the maps is the same for every group
    and lies in the operand's first row, the maps reach its rows from there,
    and what is counted in 32 bits is the start of a row, which the bind and
    the launch hold with the operand's own rows. So a launch hands the check
    the last row of each operand, left and right: a matrix whose rows lie as
    far apart as its own rows allow is launched, where the template's rows
    would pass 32 bits, and one eight elements further apart is refused by
    the rows' own check. The launch's arguments are built over host tensors,
    with nothing launched."""
    handed: list[tuple[int, int]] = []
    check = launcher._validate_tcgen05_grouped_dynamic_ab_base_offsets

    def recorded(
        kernel: object,
        plan: dict[str, object],
        args: tuple[object, ...],
        last_start: int,
        last_group: int,
    ) -> None:
        handed.append((last_start, last_group))
        check(kernel, plan, args, last_start, last_group)

    monkeypatch.setattr(
        launcher, "_validate_tcgen05_grouped_dynamic_ab_base_offsets", recorded
    )
    workspace = torch.empty((152, 3, 128), dtype=torch.uint8).as_subclass(HostStorage)
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_dynamic_tensormap_workspace",
        lambda *args, **kwargs: workspace,
    )

    def launch(native: str, *args: torch.Tensor) -> None:
        # The module states the width of the kernel's index type for the
        # check, which judges no kernel without it.
        assert "._helion_cute_index_bits = 32\n" in native
        mock_cute_launcher_runtime(
            monkeypatch,
            lambda dtype, address, space, *, assumed_align: address,
            constexpr=(False,) * len(args),
        )
        kernel = SimpleNamespace(
            _helion_cute_wrapper_plans=wrapper_plans(native),
            _helion_cute_index_bits=32,
        )
        launcher._build_cute_schema_and_args(
            kernel, tuple(tensor.as_subclass(HostStorage) for tensor in args), (2, 1, 8)
        )

    lhs, rhs, offsets, out = _args()
    out2d = out.view(GROUPS * M, N)
    native = _rendered()[1]
    launch(native, offsets, lhs, rhs, out2d)
    _lhs, buffer, position, _offsets, _out = _window_args()
    launch(_rendered_windows(left=False)[1], offsets, lhs, buffer, out2d, position)
    assert handed == [(ROWS - 1, ROWS - 1), (ROWS - 1, BUFFER_ROWS - 1)]
    # The widest row stride that 32 bits hold for the matrix's own rows: the
    # template's packed rows at that stride pass them.
    fitting = ((1 << 31) - 1) // ROWS // 8 * 8
    assert ROWS * fitting < 1 << 31 <= (GROUPS * M - 1) * fitting
    launch(native, offsets, far_tensors.apart(lhs, fitting, 1), rhs, out2d)
    with pytest.raises(BackendUnsupported, match="32-bit row starts"):
        launch(native, offsets, far_tensors.apart(lhs, fitting + 8, 1), rhs, out2d)
    assert handed[2:] == [(ROWS - 1, ROWS - 1)]


# One compiled kernel per pull-request case: the default epilogue here. In
# the slow tier: the deepest default pipeline (every search's first seed),
# the deepest pipeline beside each larger epilogue, and the shallow one
# beside the largest under a 64-bit index type; and the first of them again
# over matrices of padded rows, which is a second compiled kernel.
@pytest.mark.cuda
@pytest.mark.parametrize(
    "schedules",
    [
        pytest.param(((5, 32, 2, torch.int32),), id="default"),
        pytest.param(
            (
                (6, 32, 2, torch.int32),
                (6, 64, 2, torch.int32),
                (6, 32, 4, torch.int32),
                (5, 64, 4, torch.int32),
                (3, 64, 4, torch.int64),
            ),
            id="boxes-and-ring",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_row_contraction_matches_the_reference_on_device(
    schedules: tuple[tuple[int, int, int, torch.dtype], ...],
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows = 256
    generator = torch.Generator(device=DEVICE).manual_seed(96)
    # Ternary operands: every product and row sum is exact in BF16.
    values = torch.randint(-1, 2, (rows, M + N), generator=generator, device=DEVICE)
    lhs = torch.empty((rows, M), dtype=torch.bfloat16, device=DEVICE)
    rhs = torch.empty((rows, N), dtype=torch.bfloat16, device=DEVICE)
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    out = torch.empty((GROUPS, M, N), dtype=torch.bfloat16, device=DEVICE)
    kernels = [
        helion.kernel(
            _row_contraction.fn,
            backend="cute",
            static_shapes=True,
            index_dtype=index_dtype,
            config=_config(
                cute_ragged_k_stages=stages,
                cute_ragged_k_store_rows=store_rows,
                cute_ragged_k_store_stages=store_stages,
            ),
        )
        for stages, store_rows, store_stages, index_dtype in schedules
    ]
    # The same rows in matrices of padded rows (8 more elements a row in
    # their storage, which hold NaN): the descriptors read the rows at the
    # row stride of the launch. In the slow case only: the padded operands
    # bind a kernel of their own.
    padded_rows = len(schedules) > 1
    padded = tuple(
        torch.full((rows, features + 8), float("nan"), dtype=lhs.dtype, device=DEVICE)[
            :, :features
        ]
        for features in (M, N)
    )
    assert [operand.stride() for operand in padded] == [(M + 8, 1), (N + 8, 1)]
    # Even groups, an empty and a one-row group, groups longer than one K
    # tile, an empty group after two with rows, one group that owns every
    # row, and no live row at all. Rows past the last group are never read:
    # they hold NaN. Then groups that leave the matrices, whose rows are the
    # rows of their interval that the matrices hold: one that starts in
    # front of row 0 and owns every row, and one in front of row 0
    # altogether before one that starts there and one that ends behind the
    # last row.
    for (number, kernel), ends in itertools.product(
        enumerate(kernels),
        (
            [0, 32, 64, 96],
            [0, 0, 1, 77],
            [0, 130, 130, 256],
            [5, 5, 5, 201],
            [0, 40, 200, 200],
            [0, 256, 256, 256],
            [0] * 4,
            [-1, 256, 256, 256],
            [-300, -5, 40, 300],
        ),
    ):
        inside = [min(max(end, 0), rows) for end in ends]
        offsets.copy_(torch.tensor(ends, device=DEVICE))
        lhs.copy_(values[:, :M])
        rhs.copy_(values[:, M:])
        live = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        live[inside[0] : inside[-1]] = True
        lhs[~live] = float("nan")
        rhs[~live] = float("nan")
        expected = torch.zeros_like(out)
        for group, (lo, hi) in enumerate(pairwise(inside)):
            if hi > lo:
                expected[group] = (lhs[lo:hi].float().T @ rhs[lo:hi].float()).to(
                    out.dtype
                )
        out.fill_(-4096)
        result = kernel(lhs, rhs, offsets, out)
        assert result is out
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
        if padded_rows and number == 0 and ends[1] != ends[0]:
            for operand, source in zip(padded, (lhs, rhs), strict=True):
                operand.copy_(source)
            out.fill_(-4096)
            assert kernel(*padded, offsets, out) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)


# The default schedule over 32-bit offsets (the common form of an expert
# layout) and, in the slow tier, the short-row one over 64-bit offsets.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("schedule", "offsets_dtype"),
    [
        pytest.param({}, torch.int32, id="default"),
        pytest.param(
            {
                "cute_ragged_k_stages": 3,
                "cute_ragged_k_store_rows": 64,
                "cute_ragged_k_store_stages": 4,
            },
            torch.int64,
            id="short-rows",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_rowless_tiles_beside_live_ones_match_the_reference_on_device(
    schedule: dict[str, int], offsets_dtype: torch.dtype
) -> None:
    """Five tiles a worker, of all three groups: live tiles through its
    pipeline and the tiles of groups without rows from its spare warp, in
    every order of the two, with every tile of one kind, and with so few
    rows that a live tile's first epilogue runs beside the spare warp's
    stores."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, m, n = 192, 4096, 2048
    assert GROUPS * (m // 256) * (n // 256) > 4 * helion.runtime.get_num_sm(DEVICE) // 2
    generator = torch.Generator(device=DEVICE).manual_seed(98)
    values = torch.randint(-1, 2, (rows, m + n), generator=generator, device=DEVICE)
    lhs = values[:, :m].to(torch.bfloat16)
    rhs = values[:, m:].to(torch.bfloat16)
    offsets = torch.zeros(GROUPS + 1, dtype=offsets_dtype, device=DEVICE)
    out = torch.empty((GROUPS, m, n), dtype=torch.bfloat16, device=DEVICE)
    kernel = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        config=_config(**schedule),
        index_dtype=torch.int32,
    )
    for ends in (
        [0, 0, 70, 70],
        [0, 70, 70, 192],
        [0, 0, 0, 192],
        [0, 192, 192, 192],
        [0, 64, 128, 192],
        [0, 4, 4, 16],
        [3, 3, 3, 4],
        [0] * 4,
    ):
        offsets.copy_(torch.tensor(ends, device=DEVICE))
        out.fill_(-4096)
        expected = torch.zeros_like(out)
        for group, (lo, hi) in enumerate(pairwise(ends)):
            if hi > lo:
                expected[group] = (lhs[lo:hi].float().T @ rhs[lo:hi].float()).to(
                    out.dtype
                )
        assert kernel(lhs, rhs, offsets, out) is out
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


# The right operand in a flat buffer and, in the slow tier, the left one in
# a buffer of padded rows. The interpreted source runs beside the kernel in
# the slow case wherever it has one result, and in the pull-request case in
# the launches whose 64-bit offsets and position are a whole turn of the
# 32-bit index type away (the right operand's own: its position is 64-bit).
@pytest.mark.cuda
@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_window_row_contraction, id="right-operand"),
        pytest.param(
            _left_window_contraction, id="left-operand", marks=pytest.mark.slow
        ),
    ],
)
def test_flat_buffer_window_matches_the_reference_on_device(
    source: Kernel[Any],
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, held, spare = 256, 200, 4096
    generator = torch.Generator(device=DEVICE).manual_seed(97)
    values = torch.randint(-1, 2, (rows, M + N), generator=generator, device=DEVICE)
    lhs = values[:, :M].to(torch.bfloat16)
    rhs = values[:, M:].to(torch.bfloat16)
    left = source is _left_window_contraction
    saved, matrix = (lhs, rhs) if left else (rhs, lhs)
    pitch, features = (LEFT_PITCH, M) if left else (N, N)
    # The buffer holds fewer rows than the matrix operand (`held` of them
    # and `spare` elements, the last row without its padding).
    buffer = torch.empty(
        (held - 1) * pitch + features + spare, dtype=lhs.dtype, device=DEVICE
    )
    # The position vector is every other element of its storage; the
    # elements between hold a position far outside the buffer.
    storage = torch.full(
        (4,), 3 << 24, dtype=torch.int32 if left else torch.int64, device=DEVICE
    )
    position = storage[::2]
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    out = torch.empty((GROUPS, M, N), dtype=torch.bfloat16, device=DEVICE)
    compiled = helion.kernel(
        source.fn,
        backend="cute",
        static_shapes=True,
        config=_config(),
        index_dtype=torch.int32,
    )
    # The source itself, interpreted: what the compiled kernel must compute.
    interpreted = helion.kernel(
        source.fn,
        backend="cute",
        static_shapes=True,
        ref_mode=helion.RefMode.EAGER,
        index_dtype=torch.int32,
    )
    dead = torch.full_like(matrix[:1], float("nan"))
    nan, inf = float("nan"), float("inf")
    # (group ends, the element the buffer's row 0 would start at, bytes the
    # right operand's position is past its 16-byte unit, turns of 2**32 the
    # source's 32-bit index arithmetic drops: the left operand's 32-bit
    # position overflows when the source multiplies it by 8, and the right
    # operand's 64-bit base and the 64-bit offsets keep their low 32 bits
    # where they meet the tile indices; the rows the buffer holds whole, or
    # ``None`` for every row of the groups; rows of the matrix operand that
    # hold one non-finite value in every feature). The buffer holds the
    # rows a case reads from it; everything else of it is NaN, as are the
    # matrix operand's rows outside the groups: a kernel that read one of
    # them would store NaN.
    for ends, base, remainder, turns, kept, poisoned in (
        ([0, 32, 64, 96], 0, 0, 0, None, {}),
        ([0, 0, 1, 77], 576, 0, 1, None, {}),
        # An infinite and a NaN row of the matrix operand meet the buffer's
        # rows (ternary values: the first group's plane holds both
        # infinities, and NaN where the buffer's row holds zero).
        ([0, 130, 130, 200], 808, 9, -1, None, {7: inf, 150: nan}),
        # The last row read ends with the buffer (its padding lies past it).
        ([5, 5, 5, 201], spare - pitch, 15, 0, None, {}),
        ([0, 200, 200, 200], spare, 0, 0, None, {}),
        # A base below zero, whose position rounds toward negative
        # infinity; then rows 56 to 256, past the rows the buffer holds
        # from its element zero.
        ([1, 40, 100, 150], -8, 15, 0, None, {120: -inf}),
        ([56, 100, 150, 256], -56 * pitch, 7, 0, None, {}),
        ([0] * 4, 96, 3, 0, None, {}),
        # Groups that leave the buffer read its in-bounds features.
        # Past its end: the
        # last group reads rows 180 to 199 of its 76. In front of it: the
        # first group reads none, the second rows 40 to 59. From eight
        # elements further in, row 199 has a prefix in the buffer.
        # Then every row in front of the buffer, and every row
        # behind it.
        ([0, 100, 180, 256], spare, 0, 0, 200, {}),
        ([0, 30, 60, 100], -40 * pitch, 5, 0, 60, {}),
        ([0, 100, 150, 200], spare + 8, 0, 0, 199, {}),
        # A suffix at the front of a buffer and a prefix at its end, each
        # beside an infinite matrix row. Zero-filling the whole row
        # would turn even its nonzero products into NaN.
        ([0, 1, 2, 5], -8, 0, 0, 4, {0: inf}),
        ([0, rows, rows, rows], -8, 0, 0, (buffer.numel() + 8 - features) // pitch, {}),
        ([0, 199, 200, 201], spare + 8, 0, 0, 199, {199: -inf}),
        ([0, 30, 60, 100], -300 * pitch, 0, 0, 0, {}),
        ([0, 30, 60, 100], (held + 40) * pitch + spare, 0, 0, 0, {}),
        # A row the buffer does not hold is still a row of its group: where
        # the matrix operand's row is NaN, so is the group's plane, as in
        # the source (whatever a read outside the buffer returns, its
        # product with NaN is NaN).
        ([0, 100, 180, 256], spare, 0, 0, 200, {230: nan}),
        ([0, 30, 60, 100], -40 * pitch, 5, 0, 60, {10: nan, 35: nan}),
        ([0, 100, 150, 200], spare + 8, 0, 0, 199, {199: nan}),
    ):
        lo, hi = ends[0], ends[-1]
        assert base % 8 == 0
        whole = torch.tensor(
            [
                base + row * pitch >= 0
                and base + row * pitch + features <= buffer.numel()
                for row in range(rows)
            ],
            device=DEVICE,
        )
        assert int(whole[lo:hi].sum()) == (hi - lo if kept is None else kept)
        # 2**32 rows more, or fewer, are none in the source's 32-bit rows.
        offsets.copy_(torch.tensor(ends, device=DEVICE) + turns * 2**32)
        if left:
            # 2**29 units more, or fewer, are 2**32 elements in 32 bits: none.
            position.copy_(torch.tensor([0, base // 8 + turns * 2**29], device=DEVICE))
        else:
            # 2**33 bytes more, or fewer, are 2**32 elements: none where the
            # source adds the base to its 32-bit row term.
            position.copy_(
                torch.tensor([2 * base + remainder + turns * 2**33, 0], device=DEVICE)
            )
        inside = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        inside[lo:hi] = True
        elements = (
            base
            + torch.arange(rows, device=DEVICE)[:, None] * pitch
            + torch.arange(features, device=DEVICE)[None, :]
        )
        live = inside[:, None] & (elements >= 0) & (elements < buffer.numel())
        # Bounds apply to each element, including partial first and last rows.
        other = torch.where(inside[:, None], matrix, dead)
        for row, value in poisoned.items():
            assert inside[row]
            other[row] = value
        read = torch.where(live, saved, 0.0)
        expected = torch.zeros_like(out)
        for group, (first, last) in enumerate(pairwise(ends)):
            if last > first:
                pair = (read, other) if left else (other, read)
                expected[group] = (
                    pair[0][first:last].float().T @ pair[1][first:last].float()
                ).to(out.dtype)
        buffer.fill_(float("nan"))
        buffer[elements[live]] = saved[live]
        operands = (buffer, other) if left else (other, buffer)
        out.fill_(-4096)
        assert compiled(*operands, position, offsets, out) is out
        torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)
        # The source has one result where it reads every row inside the
        # buffer, and where each group with a row outside it has a NaN row
        # (interpreted, a read outside the buffer returns the edge element).
        settled = all(
            bool(whole[first:last].all())
            or any(
                first <= row < last and math.isnan(value)
                for row, value in poisoned.items()
            )
            for first, last in pairwise(ends)
        )
        if settled and (turns or (left and (remainder or base < 0 or poisoned))):
            out.fill_(-4096)
            interpreted(*operands, position, offsets, out)
            torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)

    # Row -1 has a suffix in the buffer and no matrix row. Its nonfinite
    # product still belongs to its group even when neither descriptor has
    # a whole row there.
    offsets.copy_(torch.tensor([-1, 0, 0, 0], device=DEVICE))
    position.zero_()
    position[1 if left else 0] = 2 if left else 32
    buffer.zero_()
    buffer[0] = inf
    expected = torch.zeros_like(out)
    if left:
        expected[0, pitch - 16, :] = nan
    else:
        expected[0, :, pitch - 16] = nan
    operands = (buffer, other) if left else (other, buffer)
    out.fill_(-4096)
    compiled(*operands, position, offsets, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)

    if not left:
        # Row 0 is cut by the front of the buffer. Its finite product
        # cancels row 1 in column 8 before row 64 contributes H.
        # Omitting that first product makes 1.5*H + H overflow FP32.
        h = 2.0**127
        other.fill_(1)
        buffer.zero_()
        buffer[0], buffer[N], buffer[64 * N] = -1.5 * h, 1.5 * h, h
        offsets.copy_(torch.tensor([0, 65, 65, 65], device=DEVICE))
        position[0] = -16
        expected.zero_()
        expected[0, :, 8] = h
        out.fill_(-4096)
        compiled(other, buffer, position, offsets, out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
def test_cut_rows_in_the_first_mma_instructions_on_device() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    lhs = (torch.arange(32 * M, device=DEVICE).reshape(32, M) % 5 - 2).bfloat16()
    buffer = (torch.arange(15 * N, device=DEVICE) % 7 - 3).bfloat16()
    offsets = torch.zeros(GROUPS + 1, dtype=torch.int64, device=DEVICE)
    position = torch.empty(1, dtype=torch.int64, device=DEVICE)
    out = lhs.new_empty((GROUPS, M, N))
    compiled = helion.kernel(
        _window_row_contraction.fn,
        backend="cute",
        static_shapes=True,
        config=_config(cute_ragged_k_store_rows=64),
        index_dtype=torch.int32,
    )
    # Both edges occur in the first MMA instruction, then on opposite
    # sides of its boundary. Each contributes its own masked row product.
    for base, count in ((-8, 16), (-N - 8, 17)):
        offsets[1:] = count
        position.fill_(2 * base)
        address = (
            base
            + torch.arange(count, device=DEVICE)[:, None] * N
            + torch.arange(N, device=DEVICE)
        )
        valid = (address >= 0) & (address < buffer.numel())
        rhs = torch.zeros((count, N), dtype=buffer.dtype, device=DEVICE)
        rhs[valid] = buffer[address[valid]]
        out.fill_(113)
        compiled(lhs, buffer, position, offsets, out)
        expected = (lhs[:count].float().T @ rhs.float()).to(out.dtype)
        torch.testing.assert_close(out[0], expected, rtol=0, atol=0)
        assert not out[1:].any()


# The boundary table on the device, one binding a case (two compiles each:
# the kernel and the source's ordinary lowering).
@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.parametrize("name", list(_TABLES))
def test_boundary_table_matches_both_references_on_device(name: str) -> None:
    """Every cell of the boundary table (``_TABLES``): the kernel and the
    source's ordinary lowering store the same three planes, the ones of
    ``_table_result``, and so does the interpreted source in every group
    but one between two operands that lie apart (``_Cell.between``): no
    operand's extent takes a row out of a group. The ordinary lowering
    reads in front of its operands, which lie three rows into their
    storage behind a finite value."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    table = _TABLES[name]
    kernels = {
        "the kernel": helion.kernel(
            table.source.fn,
            backend="cute",
            static_shapes=True,
            config=_config(),
            index_dtype=torch.int32,
        ),
        "the ordinary lowering": helion.kernel(
            table.source.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        ),
        "the interpreted source": helion.kernel(
            table.source.fn,
            backend="cute",
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
            index_dtype=torch.int32,
        ),
    }
    for cell in table.cells:
        operands = _table_operands(table, cell, torch.device(DEVICE), 3.0)
        expected = _table_result(table, cell, operands)
        assert bool(expected.isnan().any()) == bool(cell.nan), cell
        for reader, kernel in kernels.items():
            args = _table_args(table, cell, operands)
            kernel(*args)
            # (a group between two operands that lie apart: ``_Cell.between``)
            compared = [
                group
                for group in range(GROUPS)
                if reader != "the interpreted source" or group not in cell.between
            ]
            torch.testing.assert_close(
                args[-1][compared],
                expected[compared],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda text, cell=cell, reader=reader: f"{reader}, {cell}: {text}",
            )


@pytest.mark.slow
@pytest.mark.cuda
def test_a_row_reached_through_a_wrapped_index_on_device() -> None:
    """All three readers preserve NaN reached by the wrapped flat subscript."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    table, cell = _TABLES["right window"], _WRAPPED_CELL
    operands = _table_operands(table, cell, torch.device(DEVICE), 3.0)
    settings: dict[str, dict[str, Any]] = {
        "the kernel": {"config": _config()},
        "the ordinary lowering": {"autotune_effort": "none"},
        "the interpreted source": {"ref_mode": helion.RefMode.EAGER},
    }
    for reader, setting in settings.items():
        kernel = helion.kernel(
            table.source.fn,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            **setting,
        )
        args = _table_args(table, cell, operands)
        kernel(*args)
        assert not args[-1][1:].any(), reader
        assert args[-1][0].isnan().all(), reader
        # A vote that looked only at group zero would silently zero the last
        # plane after the wrapped interval moves to the final group.
        offsets, out = args[-2:]
        offsets[:-1] = _WRAPPED_ROW
        offsets[-1] = _WRAPPED_ROW + 1
        out.fill_(17)
        kernel(*args)
        assert not out[:-1].any(), reader
        assert out[-1].isnan().all(), reader
        if reader == "the kernel":
            # The long group revisits buffer row zero after a full period.
            # Only rows 0 and 1 exist in the matrix. Its paired product
            # with infinity is infinite until the wrapped 0 * inf adds NaN.
            matrix, buffer, position, offsets, out = args
            matrix.fill_(1)
            buffer.fill_(2)
            buffer[3] = float("inf")
            offsets[0] = 0
            offsets[1:] = _WRAPPED_ROW + 1
            kernel(*args)
            expected = torch.full_like(out[0], 4)
            expected[:, 3] = torch.nan
            torch.testing.assert_close(out[0], expected, rtol=0, atol=0, equal_nan=True)
            assert not out[1:].any()
            operands = _table_operands(table, cell, torch.device(DEVICE), 3.0)


@pytest.mark.cuda
def test_a_wrapped_padded_left_operand_keeps_its_nonfinite_feature() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    table = _TABLES["left window"]
    buffer, matrix = _table_operands(table, table.cells[0], torch.device(DEVICE), 0.0)
    args = _table_args(table, table.cells[0], (buffer, matrix))
    _, _, position, offsets, out = args
    pitch = table.pitch(0)
    divisor = math.gcd(1 << 32, pitch)
    period = (1 << 32) // divisor
    position.zero_()
    buffer.fill_(1)
    buffer[2 * pitch + 7] = float("inf")
    kernel = helion.kernel(
        table.source.fn,
        backend="cute",
        static_shapes=True,
        config=_config(),
        index_dtype=torch.int32,
    )
    # The wrapped row at period + 2 reaches exactly one nonfinite feature.
    # A short interval walks rows. A long one solves the modular index
    # over the buffer's candidates; pitch/divisor is 65 here.
    for count in (2, 1 + (buffer.numel() + divisor - 1) // divisor):
        offsets[0] = period + 1
        offsets[1:] = period + 1 + count
        out.fill_(18)
        kernel(*args)
        expected = torch.zeros_like(out[0])
        expected[7, :] = torch.nan
        torch.testing.assert_close(out[0], expected, rtol=0, atol=0, equal_nan=True)
        assert not out[1:].any()


@pytest.mark.cuda
def test_wrapped_groups_reread_strided_offsets_and_keep_wide_tail_lanes() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    matrix = torch.ones((2, M), dtype=torch.bfloat16, device=DEVICE)
    buffer = matrix.new_zeros(16 * N)
    position = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    offsets = torch.full(
        (GROUPS + 1,), _WRAPPED_ROW + 1, dtype=torch.int64, device=DEVICE
    )
    offsets[0] = _WRAPPED_ROW
    out = matrix.new_empty((GROUPS, M, N))
    kernel = helion.kernel(
        _window_row_contraction.fn,
        backend="cute",
        static_shapes=True,
        config=_config(),
        index_dtype=torch.int32,
    )
    run = kernel.bind((matrix, buffer, position, offsets, out)).compile_config(
        _config()
    )
    storage = torch.full(
        (2 * offsets.numel(),), _WRAPPED_ROW, dtype=offsets.dtype, device=DEVICE
    )
    strided = storage[::2]
    strided.copy_(offsets)
    buffer[7] = torch.nan
    out.fill_(-33)
    run(matrix, buffer, position, strided, out)
    expected = torch.zeros_like(out)
    expected[0, :, 7] = torch.nan
    torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)

    # The ordinary unmasked lowering executes one K tile for the positive
    # low eight rows. Its lane predicate compares with the full 64-bit count.
    offsets[1:] = _WRAPPED_ROW + (1 << 32) + 8
    buffer.zero_()
    buffer[8 * N + 7] = torch.nan
    out.fill_(-33)
    run(matrix, buffer, position, offsets, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)

    # The next K tile does not run. Put different NaNs in lanes 63 and 64
    # through the wrap; only the first column should propagate.
    offsets[0] = _WRAPPED_ROW - 56
    offsets[1:] = _WRAPPED_ROW - 56 + (1 << 32) + 8
    buffer.zero_()
    buffer[7 * N + 7] = torch.nan
    buffer[8 * N + 9] = torch.nan
    out.fill_(-33)
    run(matrix, buffer, position, offsets, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)


def _assignments(native: str) -> dict[str, list[str]]:
    """The assignments of a kernel module by target name."""
    found: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(native)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found.setdefault(node.targets[0].id, []).append(ast.unparse(node.value))
    return found


# The device fetches inside the first 2**17 bytes behind the base of a
# descriptor rewritten for a group (``tensormap_fetch_window``), where the
# descriptor was built for an operand of at least that size.
@cpu_render
def test_every_descriptor_starts_at_its_operands_first_row() -> None:
    """A group's descriptor of an operand starts at the operand's first row,
    whatever the group and whatever the operand spans: the fetch window
    behind it is the operand's own memory wherever the operand holds the
    window, behind a short group at the operand's end as behind any other.
    No statement depends on what an operand spans: the kernels of matrices
    under the window (96 rows), over it (1,024 rows: 128 rows of the left
    operand's 512 BF16 features and 256 of the right one's 256 are 2**17
    bytes), of rows that lie apart, and of a flat buffer on either side
    differ in the rows they hold, and in nothing else."""
    lhs, rhs, offsets, out = _args()
    spaced = torch.empty((2 * ROWS, M), dtype=lhs.dtype)[::2]
    assert spaced.numel() * 2 < 1 << 17 <= ROWS * spaced.stride(0) * 2
    small = _rendered()[1]
    renders = {
        "over the window": _bind(_row_contraction, _args(rows=1024)),
        "rows apart": _bind(_row_contraction, (spaced, rhs, offsets, out)),
    }
    natives = {}
    for name, bound in renders.items():
        natives[name] = native = _embedded_sources(bound.to_code(_config()))[0]
        differing = set(native.splitlines()) ^ set(small.splitlines())
        assert all(
            line.strip().startswith(("ragged_k_a_rows = ", "ragged_k_weight_rows = "))
            or "_helion_cute_wrapper_plans = " in line
            or "# src[" in line
            for line in differing
        ), (name, differing)
    for native in (
        small,
        _rendered_windows(left=False)[1],
        _rendered_windows(left=True)[1],
    ):
        assert "row_shift" not in native
        assert "ragged_k_fetch_windows" not in wrapper_plans(native)[0]
        found = _assignments(native)
        for operand, tensormap in (("a", "b"), ("weight", "a")):
            (base,) = found[f"tcgen05_grouped_tensormap_{tensormap}_base"]
            assert base == f"{operand}.iterator + ragged_k_{operand}_first"
            (tile,) = found[f"g{tensormap.upper()}_tma"]
            assert tile.startswith(
                f"cute.local_tile(cute.domain_offset((0, ragged_k_{operand}_row), "
                f"tma_tensor_{tensormap}), (256, 64), "
            )
    # A matrix's descriptor starts at the matrix's first element for every
    # group, the shortest ones at its end among them: the statements of the
    # 1,024-row kernel, run on integers (``_matrix_reads`` asserts the start
    # and that the descriptor lies inside the matrix).
    tall = natives["over the window"]
    for start, k in ((1019, 5), (1023, 1), (0, 5), (600, 127), (100, 900), (0, 1024)):
        for operand in ("a", "weight"):
            assert _matrix_reads(tall, operand, start, k, rows=1024) == list(
                range(start, start + k)
            )


@cpu_render
def test_operand_templates_keep_the_class_the_host_gave_them() -> None:
    """The packed template's operands are stand-ins, and what the grouped
    lowering decides from their size is no fact of the in-place kernel's
    operands. Where the template's rows hold the device's fetch window it
    starts a short group's row map in front of the group; where they do not
    it puts the rows' template into the small class. The kernel takes
    neither: its descriptors start at an operand's first row, the proof says
    what they hold of the window, and both operand templates keep the class
    the host gave them whatever the output's size. The D template alone
    takes the small class, as in every grouped kernel. The same of the
    plan: the rows that the template's row maps keep of the window, which
    the grouped lowering records for the launcher, are no entry of the
    kernel's plan."""
    clear = "_cute_select_small_alloc_class("
    rows_clear = f"{clear}tcgen05_grouped_tensormap_b_smem_ptr, 5)"
    store_clear = f"{clear}tcgen05_grouped_d_tensormap_smem_ptr, 0)"
    # The grouped lowering clears the rows' template of the small output,
    # in the text the kernel's edit names, and shifts none of its row maps.
    small_template, small = _rendered_small_output()
    assert small_template.count(rows_clear) == 1
    assert "row_shift" not in small_template
    for native in (_rendered()[1], small):
        clears = [line.strip() for line in native.splitlines() if clear in line]
        assert clears == [store_clear]
        assert "row_shift" not in native
    # Either operand's template, should the grouped lowering clear it.
    lines = [
        "        m.init_tensormap_from_atom(a, tcgen05_grouped_tensormap_a_smem_ptr, 5)",
        f"        {clear}tcgen05_grouped_tensormap_a_smem_ptr, 5)",
        "        m.init_tensormap_from_atom(b, tcgen05_grouped_tensormap_b_smem_ptr, 5)",
        f"        {rows_clear}",
        f"    {store_clear}",
        "",
    ]
    kept = [line for line in lines if clear not in line or line.endswith(store_clear)]
    assert without_row_window("\n".join(lines)) == "\n".join(kept)
    # The statement in another text would stay in the kernel: refused by name.
    for operand in "ab":
        respelled = f"{clear}tcgen05_grouped_tensormap_{operand}_smem_ptr, warp_id=5)"
        with pytest.raises(BackendUnsupported, match="into the small class in a text"):
            without_row_window(f"        {respelled}\n    {store_clear}\n")
    # The kernel's plan of the natural source records no rows of the
    # window.
    _code, native, _template_grouped = _rendered()
    assert "row_fetch_window_rows" not in wrapper_plans(native)[0]


@cpu_render
def test_a_matrix_that_spans_the_fetch_window_holds_it() -> None:
    """A matrix's descriptor is built for the tensor of a launch and starts
    at its first element. The device judges a descriptor by what its rows
    span at their distance, so a matrix of rows that lie apart may span the
    fetch window (2**16 two-byte elements) and end before the window does:
    the device would fetch behind it. Such a matrix is refused by name at
    bind, and by the launcher where a launch reuses a compiled kernel; one
    that spans less than the window and one that holds it are taken."""
    lhs, rhs, offsets, out = _args()
    window = 1 << 16
    # Two rows, every ``apart``-th row of a storage: they span 2 * apart
    # rows of features and end apart + 1 rows behind the first element.
    for operand, features in ((0, M), (1, N)):
        storage = torch.empty((window // features + 1, features), dtype=lhs.dtype)
        least = window // (2 * features)
        most = window // features - 1
        for apart, proved in (
            (least - 1, True),
            (least, False),
            (most - 1, False),
            (most, True),
        ):
            matrix = storage[::apart][:2]
            assert matrix.shape == (2, features)
            stride = apart * features
            ends = stride + features
            assert (2 * stride >= window > ends) is not proved
            operands = (matrix, rhs) if operand == 0 else (lhs, matrix)
            bound = _bind(_row_contraction, (*operands, offsets, out))
            spec = bound.config_spec
            assert (_proof(bound) is not None) is proved, (operand, apart)
            if proved:
                assert spec.cute_ragged_k_gemm_refusal is None
                assert spec.cute_ragged_k_gemm_facts is not None
                continue
            assert spec.cute_ragged_k_gemm_facts is None
            assert not any(
                seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
            )
            with pytest.raises(InvalidConfig) as refused:
                spec.normalized_config(_config())
            name = ("lhs", "rhs")[operand]
            assert str(refused.value) == (
                "cute_ragged_k_gemm is refused for this per-group row contraction: "
                f"the matrix {name} of 2 rows that lie {stride} elements apart "
                f"spans the device's fetch window of {window} elements and ends "
                f"{ends} elements behind its first; the lowering reads a matrix "
                f"that spans fewer than {window} elements or holds at least as "
                "many behind its first"
            )
            assert "tcgen05" not in bound.to_code(spec.default_config())
    # A launch that reuses a compiled kernel builds the descriptor for its
    # own tensor: the launcher judges that tensor the same way.
    grouped = dict(wrapper_plans(_rendered()[1])[0]) | {RAGGED_K_PLAN_KEY: (2, 2)}
    out2d = out.view(GROUPS * M, N)
    storage = torch.empty((window // M + 1, M), dtype=lhs.dtype)

    def tensor_arg(
        plan: dict[str, object], args: tuple[object, ...], key: str, operand: str
    ) -> torch.Tensor:
        return cast("torch.Tensor", args[cast("int", plan[key])])

    with patch(
        "helion.runtime.cute.launcher._tcgen05_grouped_dynamic_ab_tensor_arg",
        tensor_arg,
    ):
        # (the launch's check takes the kernel whose plans it reads)
        kernel = SimpleNamespace(
            _helion_cute_wrapper_plans=wrapper_plans(_rendered()[1])
        )
        check = functools.partial(
            _validate_tcgen05_grouped_dynamic_ab_tensormaps,
            kernel_plans=kernel._helion_cute_wrapper_plans,
        )
        check(grouped, (offsets, storage[::63][:2], rhs, out2d))
        check(grouped, (offsets, storage[::127][:2], rhs, out2d))
        with pytest.raises(
            BackendUnsupported,
            match="operand A spans the device's fetch window of 131072 bytes by the "
            "distance of its rows and ends 66560 bytes behind its first element",
        ):
            check(grouped, (offsets, storage[::64][:2], rhs, out2d))


@cpu_render
def test_a_flat_buffers_descriptor_holds_the_fetch_window_inside_the_buffer() -> None:
    # The buffer holds 1,024 rows of 256 features, four times the fetch
    # window of 2**16 elements.
    pitch, elements, window = N, 1024 * N, 1 << 16
    native = _embedded_sources(
        _bind(_window_row_contraction, _window_args(elements=elements)).to_code(
            _config()
        )
    )[0]
    found = _assignments(native)
    # The buffer's descriptor starts in the buffer's first row for every
    # group, however short and wherever its rows lie.
    assert "row_shift" not in native
    (base,) = found["tcgen05_grouped_tensormap_a_base"]
    assert base == "weight.iterator + ragged_k_weight_first"
    (tile,) = found["gA_tma"]
    assert tile.startswith(
        "cute.local_tile(cute.domain_offset((0, ragged_k_weight_row), "
        "tma_tensor_a), (256, 64), "
    )
    # Wherever the position (in bytes) puts the source's row 0: at each of
    # the 32 units of a row, 16 rows into the buffer, a row and a unit in
    # front of it, and far outside it on either side. The descriptor starts
    # on a 16-byte unit of the buffer's first row, and the window behind it
    # is the buffer's: the statements, run on integers.
    starts = set()
    for position in (
        *range(0, 2 * pitch, 16),
        16 * 2 * pitch,
        -2 * pitch - 16,
        2 * (elements + 5 * pitch) + 32,
        48 - (1 << 40),
        (1 << 33) + 496,
    ):
        first = int(_grid(native, (position,))["ragged_k_weight_first"])
        assert first == (position // 16 * 8) % pitch
        assert first + window <= elements
        starts.add(first)
    assert starts == set(range(0, pitch, 8))


@cpu_render
def test_a_buffer_holds_the_fetch_window_behind_its_whole_first_row() -> None:
    # A descriptor may start at any 16-byte unit of the buffer's first row
    # (the position is device data, on such a unit), so a buffer that holds
    # 2**16 elements must hold them behind the last unit of that row, 8
    # elements before its end; a smaller buffer of contiguous rows has no
    # fetch window. The sizes between are refused by name.
    window = 1 << 16

    def sentence(name: str, elements: int, features: int, pitch: int) -> str:
        rows = (elements - features) // pitch + 1
        return (
            "cute_ragged_k_gemm is refused for this per-group row contraction: "
            f"the flat buffer {name} of {elements} elements, {rows} rows that "
            f"lie {pitch} elements apart, does not hold the device's fetch "
            f"window of {window} elements behind every 16-byte unit of its "
            "first row, where its descriptor may start; the lowering reads a "
            f"buffer that neither holds nor spans {window} elements, or one "
            f"of at least {window + pitch - 8} elements"
        )

    for elements, proved in (
        (window - 8, True),
        (window, False),
        (window + N - 16, False),
        (window + N - 8, True),
    ):
        bound = _bind(_window_row_contraction, _window_args(elements=elements))
        assert (_proof(bound) is not None) is proved
        spec = bound.config_spec
        if proved:
            assert spec.cute_ragged_k_gemm_refusal is None
            native = _embedded_sources(bound.to_code(_config()))[0]
            # The same statements on either side: the descriptor starts in
            # the buffer's first row.
            assert "row_shift" not in native
            assert "_base = weight.iterator + ragged_k_weight_first\n" in native
            continue
        assert spec.cute_ragged_k_gemm_facts is None
        assert not any(
            seed.get("cute_ragged_k_gemm") for seed in spec.compiler_seed_configs
        )
        with pytest.raises(InvalidConfig) as refused:
            spec.normalized_config(_config())
        assert str(refused.value) == sentence("buffer", elements, N, N)
        # The kernel binds, and renders without the lowering.
        assert "tcgen05" not in bound.to_code(spec.default_config())
    # The left operand's buffer, at its own pitch.
    left = _bind(_left_window_contraction, _left_window_args(elements=window + 8))
    assert _proof(left) is None
    with pytest.raises(InvalidConfig, match=f"flat buffer left of {window + 8} "):
        left.config_spec.normalized_config(_config())
    held = _left_window_args(elements=window + LEFT_PITCH - 8)
    assert _proof(_bind(_left_window_contraction, held)) is not None
    # The device judges a descriptor by what its rows span at their distance
    # (``test_a_matrix_that_spans_the_fetch_window_holds_it``), and the rows
    # of a buffer span the padding behind the last of them, which is no
    # element of the buffer: padded rows span the window before the buffer
    # holds it. Rows of 512 features that lie 1,024 elements apart: 64 of
    # them hold 65,024 elements and span 2**16, and 63 span fewer.
    pitch = 2 * M
    assert 63 * pitch + M < window == 64 * pitch
    for elements, proved in (
        (63 * pitch + M - 8, True),
        (63 * pitch + M, False),
        (window - 8, False),
        (window + pitch - 16, False),
        (window + pitch - 8, True),
    ):
        wide = _bind(_wide_rows_contraction, _left_window_args(elements=elements))
        assert (_proof(wide) is not None) is proved, elements
        if proved:
            assert wide.config_spec.cute_ragged_k_gemm_refusal is None
            continue
        assert wide.config_spec.cute_ragged_k_gemm_facts is None
        with pytest.raises(InvalidConfig) as refused:
            wide.config_spec.normalized_config(_config())
        assert str(refused.value) == sentence("left", elements, M, pitch)
    # A program the proof does not hold keeps the general sentence.
    other = _bind(_scaled_row_contraction, _args()).config_spec
    assert other.cute_ragged_k_gemm_refusal is None


# The device scene of the fetch window (``rewrite_operands``): short groups at
# the two ends of a row operand whose neighbouring pages are watched
# (``helion._testing.cuda_page_touch``). The operand is a whole number of UVM
# blocks, so that it begins on a block's edge as it ends on one: a page that
# a launch touches in front of its first row or behind its last row shows.
# 2**16 two-byte elements, the fetch window, are 18.3 rows of 3584 features.
SCENE_ROWS, SCENE_FEATURES = 2048, 3584
_SCENE_BLOCK = SCENE_ROWS * SCENE_FEATURES * 2  # a row operand: 14 MiB
assert _SCENE_BLOCK % UVM_BLOCK_BYTES == 0
_SCENE_SMALL_ROWS = 16  # consecutive, they span less than the fetch window
# The watched margins are as long as the farthest position the buffer is read
# from, five rows past the operand's own length: a launch that took such a
# position for an address would still land in watched pages.
_SCENE_MARGIN_BLOCKS = 8
assert _SCENE_MARGIN_BLOCKS * UVM_BLOCK_BYTES >= (SCENE_ROWS + 5) * SCENE_FEATURES * 2


@pytest.mark.slow
@pytest.mark.cuda
def test_short_groups_read_nothing_outside_a_row_operand_on_device() -> None:
    """One row operand lies in managed memory with watched pages in front of
    its first row and behind its last row. The launches contract a short
    first and a short last group (5 rows each; the fetch window is 19) with
    that operand on the left, on the right and as the right operand's flat
    buffer. The buffer is then read from six other positions, which the
    kernel learns on the device: three rows in front of it and three rows
    past its end, each also with the rows 16 bytes off the buffer's own (so
    that one row is cut by the buffer's end), and wholly in front of it and
    behind it. The descriptor fills a partial row with zeros and the
    epilogue reads its valid features from the buffer. Four matrices that end at the operand's last row follow, in four
    groups each: its last 16 rows, which span less than the fetch window;
    every other row of its last 32, as many elements over twice the span,
    which spans the window; every other row of its last 16, rows that lie
    apart and still span less; and its last two rows, the smallest matrix
    the lowering reads. The kernel of the 16 consecutive rows is
    then launched on the 16 rows that lie apart, as a launch that reuses a
    compiled kernel does it: a descriptor starts at its matrix's first row
    whatever the matrix spans, so the kernel compiled for a matrix under the
    window reads one that spans it as well. Last, whole K tiles outside an
    operand. The operand is the matrix beside a flat buffer that holds rows
    the matrix does not: 70 rows in front of the matrix's first row, with a
    first group that starts there (its first K tile has every row
    coordinate below zero on the matrix), and 70 rows behind its last row,
    with a last group that ends there (a K tile past the matrix's
    descriptor). And the operand is the buffer once more, 70 rows behind
    the source's row 0: the first K tile of the second group lies in front
    of the buffer whole. Every kernel is compiled and launched once before
    the observation starts; the launches under test are one observation,
    and no page in front of the operand or behind it may be touched in it.
    The references are made from a copy of the operand's values in ordinary
    device memory, so that the launches alone read the operand."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, features, small_rows = SCENE_ROWS, SCENE_FEATURES, _SCENE_SMALL_ROWS
    generator = torch.Generator().manual_seed(98)

    def values() -> torch.Tensor:
        # Small integers: every product and every sum of a group is exact.
        drawn = torch.randint(-2, 3, (rows, features), generator=generator)
        return drawn.to(torch.bfloat16)

    edge_values = values()
    copy = edge_values.to(DEVICE)
    other = values().to(DEVICE)

    def last(source: torch.Tensor, count: int) -> torch.Tensor:
        return source[rows - count :]

    window = 1 << 17
    position = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    out = torch.empty((4, features, features), dtype=torch.bfloat16, device=DEVICE)
    matrices = helion.kernel(
        _row_contraction.fn,
        backend="cute",
        static_shapes=True,
        config=_config(),
        index_dtype=torch.int32,
    )
    buffered = helion.kernel(
        _window_row_contraction.fn,
        backend="cute",
        static_shapes=True,
        config=_config(),
        index_dtype=torch.int32,
    )
    ends = [0, 5, rows // 2, rows - 5, rows]
    small_ends = [0, 4, 8, 12, small_rows]
    few = other[:small_rows]

    def held(base: int) -> torch.Tensor:
        """Contiguous flat-buffer elements present from this base."""
        flat = copy.view(-1)
        seen = torch.zeros_like(flat)
        start, end = max(0, -base), min(flat.numel(), flat.numel() - base)
        if start < end:
            seen[start:end] = flat[start + base : end + base]
        return seen.view_as(copy)

    def moved(lead: int) -> torch.Tensor:
        """The rows the kernel reads of ``other`` as a flat buffer that
        holds ``lead`` rows in front of the source's row 0 (below zero: row
        0 lies in front of the buffer), by the source's rows: zeros where
        the buffer holds none."""
        seen = torch.zeros_like(other)
        if lead >= 0:
            seen[: rows - lead] = other[lead:]
        else:
            seen[-lead:] = other[: rows + lead]
        return seen

    with tensor_at_block_end(
        (rows, features), torch.bfloat16, margin_blocks=_SCENE_MARGIN_BLOCKS
    ) as operand:
        # (filled from the CPU: a device copy would touch the pages itself)
        operand.write(edge_values)
        edge = operand.tensor
        # The matrices that end at the operand's last row, and the same rows
        # of the copy for the references.
        small, small_copy = last(edge, small_rows), last(copy, small_rows)
        spaced = last(edge, 2 * small_rows)[1::2]
        spaced_copy = last(copy, 2 * small_rows)[1::2]
        spaced_small, spaced_small_copy = small[1::2], small_copy[1::2]
        assert small.numel() * 2 == spaced.numel() * 2 < window
        assert spaced.size(0) * spaced.stride(0) * 2 >= window
        assert spaced_small.size(0) * spaced_small.stride(0) * 2 < window
        # (kernel, operands, the two row matrices of the reference, group ends)
        launches = [
            (matrices, (edge, other), (copy, other), ends),
            (matrices, (other, edge), (other, copy), ends),
            (buffered, (other, edge.view(-1), position), (other, copy), ends),
            *(
                (
                    buffered,
                    # (the source's base is ``(position[0] // 16) * 8`` elements)
                    (
                        other,
                        edge.view(-1),
                        torch.tensor([2 * base], dtype=torch.int64, device=DEVICE),
                    ),
                    (other, held(base)),
                    ends,
                )
                for base in (
                    -3 * features,
                    3 * features,
                    3 * features + 8,
                    -3 * features - 8,
                    -(rows + 5) * features,
                    (rows + 5) * features,
                )
            ),
            (matrices, (small, few), (small_copy, few), small_ends),
            (matrices, (spaced, few), (spaced_copy, few), small_ends),
            (
                matrices,
                (spaced_small, few[:8]),
                (spaced_small_copy, few[:8]),
                [0, 2, 4, 6, 8],
            ),
            (
                matrices,
                (last(edge, 2), few[:2]),
                (last(copy, 2), few[:2]),
                [0, 1, 1, 2, 2],
            ),
            *(
                (
                    buffered,
                    (
                        edge,
                        other.view(-1),
                        torch.tensor(
                            [2 * lead * features], dtype=torch.int64, device=DEVICE
                        ),
                    ),
                    (copy, moved(lead)),
                    group_ends,
                )
                for lead, group_ends in (
                    (70, [-70, 5, rows // 2, rows - 5, rows]),
                    (-70, [0, 5, rows // 2, rows - 5, rows + 70]),
                )
            ),
            (
                buffered,
                (
                    other,
                    edge.view(-1),
                    torch.tensor(
                        [-2 * 70 * features], dtype=torch.int64, device=DEVICE
                    ),
                ),
                (other, held(-70 * features)),
                ends,
            ),
        ]
        cases = []
        for kernel, operands, (lhs, rhs), group_ends in launches:
            offsets = torch.tensor(group_ends, dtype=torch.int64, device=DEVICE)
            # (a row outside the matrix meets zeros: it adds nothing)
            held_ends = [min(max(end, 0), lhs.size(0)) for end in group_ends]
            expected = torch.stack(
                [
                    (lhs[lo:hi].float().T @ rhs[lo:hi].float()).to(out.dtype).cpu()
                    for lo, hi in pairwise(held_ends)
                ]
            )
            # Compile, and launch once before the observation.
            kernel(*operands, offsets, out)
            cases.append((kernel, (*operands, offsets, out), expected))
        # The kernel compiled for the consecutive rows, for the rows that lie
        # apart: the compiled config takes tensors without a rebind.
        _kernel, compiled_for, _expected = cases[9]
        _kernel, _args_apart, expected_apart = cases[10]
        launch = matrices.bind(compiled_for).compile_config()
        torch.cuda.synchronize()
        operand.reset()
        for kernel, args, expected in cases:
            out.fill_(-4096)
            kernel(*args)
            torch.cuda.synchronize()
            assert torch.equal(out.cpu(), expected)
        out.fill_(-4096)
        launch(spaced, *compiled_for[1:])
        torch.cuda.synchronize()
        assert torch.equal(out.cpu(), expected_apart)
        touches = operand.touches()
    assert touches.past_end_pages == 0, (
        f"read up to {touches.past_end_reach} bytes behind the operand"
    )
    assert touches.front_pages == 0, (
        f"read up to {touches.front_reach} bytes in front of the operand"
    )
    if not touches.observable:
        pytest.skip("a device read of the operand or of a margin did not show")


@cpu_render
def test_the_in_place_kernel_keeps_the_templates_launch_guard() -> None:
    """The packed template's tensors are stand-ins, none of which its bind
    proves apart from another, so its worklist carries the launch guard of a
    stored tensor that may share bytes with a loaded one
    (``helion_mma_dag_alias``), and the in-place kernel keeps that plan
    behind the worklist's three: the template's four tensors at their
    positions and, for an operand that is a window of a flat buffer, the
    vector that the device reads the window's position from.

    The guard that the launcher finds for those plans, on CPU tensors in the
    order of a launch (the offsets, the left operand, the right one, the
    output): tensors of their own pass, and an output that lies in the right
    operand's memory is refused."""
    *worklist, guard = wrapper_plans(_rendered()[1])
    assert [plan["kind"] for plan in worklist] == [
        "tcgen05_grouped_static_persistent",
        "tcgen05_ab_tma",
        "tcgen05_d_tma",
    ]
    assert guard["kind"] == "helion_mma_dag_alias"
    assert guard["family"] == "grouped worklist"
    names, stored, positions = (
        guard["tensor_names"],
        guard["stored"],
        guard["tensor_idx"],
    )
    assert dict(zip(names, stored, strict=True)) == {
        "a": False,
        "weight": False,
        "offsets": False,
        "out": True,
    }
    assert dict(zip(names, positions, strict=True)) == {
        "offsets": 0,
        "a": 1,
        "weight": 2,
        "out": 3,
    }
    *_worklist, windowed = wrapper_plans(_rendered_windows(left=False)[1])
    assert windowed["tensor_names"] == [*names, "ragged_k_weight_field"]
    assert windowed["stored"] == [*stored, False]
    assert windowed["tensor_idx"] == [*positions, 4]

    lhs, rhs, offsets, out = _args()
    launch = (offsets, lhs, rhs, out)
    checked = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=wrapper_plans(_rendered()[1])),
        launch,
    )
    assert checked is not None
    checked.check(launch)
    shared = torch.empty(rhs.numel() + out.numel(), dtype=rhs.dtype)
    weights = shared[: rhs.numel()].view(rhs.shape)
    inside = shared[: out.numel()].view(out.shape)
    with pytest.raises(BackendUnsupported, match="grouped worklist"):
        checked.check((offsets, lhs, weights, inside))
    checked.check((offsets, lhs, weights, shared[rhs.numel() :].view(out.shape)))


@helion.kernel(static_shapes=True)
def _sm100_gather_wgrad_direct(
    x: torch.Tensor, idx: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    groups = offsets.size(0) - 1
    hidden = x.size(1)
    columns = dy.size(1)
    out = torch.empty([groups, hidden, columns], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        end = offsets[group + 1]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=block_k):
            token = idx[slot_tile]
            left = x[token, m_tile]
            acc = torch.addmm(acc, left.T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _sm100_grouped_wgrad_nozero(
    x: torch.Tensor, dy: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    groups = offsets.size(0)
    hidden = x.size(1)
    columns = dy.size(1)
    out = torch.empty([groups, hidden, columns], dtype=x.dtype, device=x.device)
    for group_tile, m_tile, n_tile in hl.tile(
        [groups, hidden, columns], block_size=[1, 128, 128]
    ):
        group = group_tile.index.sum()
        start = torch.where(group > 0, offsets[group - 1], 0)
        end = offsets[group]
        acc = hl.zeros([m_tile, n_tile], dtype=torch.float32)
        for slot_tile in hl.tile(start, end, block_size=64):
            acc = torch.addmm(acc, x[slot_tile, m_tile].T, dy[slot_tile, n_tile])
        out[group, m_tile, n_tile] = acc.to(x.dtype)
    return out


@pytest.mark.cuda
def test_ragged_k_sm100_direct_range_and_gathered_a_cuda() -> None:
    """PR-lane SM100 execution of K-gathered ``cpasync`` (int64 and int32
    indices) and ``tma_gather4`` (int32 indices) at 256x256 CLC (swizzle=2,
    leading-zero offsets), plus legacy ``hl.tile(count)`` dense TMA (256x256
    CLC), verifying:
    - partial M/N edge tiles, empty groups, ragged K tails, and NaN in row 0;
    - out-of-range tokens (< 0, >= a_rows, and int64 2**32 truncation trap) and
      offsets extending past idx/rhs rows;
    - unequal operand rows (lhs_rows < rhs_rows with end > lhs_rows);
    - caller-provided aliased output rejected at launch.

    Additional tile shapes (256x512 ``tma_gather4``, 128x256, 128x128), offsets
    without leading zero, static scheduling, and the UVM past-end page-touch
    check live in ``test_ragged_k_sm100_gather4_fp16_uvm_slow_cuda``."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    generator = torch.Generator(device=DEVICE).manual_seed(77)
    # 256 * 304 * 2 = 155,648 B >= 128 KiB large-allocation fetch window.
    groups, hidden, columns, src_rows, total_slots = 4, 320, 304, 192, 256
    # Group lengths: [80, 0, 96, 80] -> tail % 64 != 0, empty=0, >64.
    # Also test an offset past total_slots (272 > 256) and out-of-range int64 tokens.
    offsets_oob = torch.tensor([0, 80, 80, 176, 272], dtype=torch.int64, device=DEVICE)
    x = (torch.randn((src_rows, hidden), generator=generator, device=DEVICE) / 4).to(
        torch.bfloat16
    )
    x[0].fill_(float("nan"))
    idx_i32 = torch.randint(
        1,
        src_rows,
        (total_slots,),
        generator=generator,
        dtype=torch.int32,
        device=DEVICE,
    )
    idx_i64 = idx_i32.to(torch.int64).clone()
    # Inject negative, >= src_rows, and 2**32 (which would truncate to NaN row 0).
    idx_i64[5] = -3
    idx_i64[17] = src_rows + 7
    idx_i64[70] = 1 << 32
    dy = (
        torch.randn((total_slots, columns), generator=generator, device=DEVICE) / 4
    ).to(torch.bfloat16)

    def _ref_gathered(idx_t: torch.Tensor, offs_t: torch.Tensor) -> torch.Tensor:
        ref = torch.zeros(
            (groups, hidden, columns), dtype=torch.bfloat16, device=DEVICE
        )
        for g in range(groups):
            s0 = max(0, min(int(offs_t[g]), total_slots))
            s1 = max(0, min(int(offs_t[g + 1]), total_slots))
            if s1 > s0:
                tok = idx_t[s0:s1]
                valid = (tok >= 0) & (tok < src_rows)
                safe_tok = torch.where(valid, tok, torch.zeros_like(tok))
                rows_x = torch.where(
                    valid[:, None], x[safe_tok].float(), torch.zeros(1, device=DEVICE)
                )
                ref[g] = (rows_x.T @ dy[s0:s1].float()).to(torch.bfloat16)
        return ref

    expected_i64 = _ref_gathered(idx_i64, offsets_oob)
    bk_g64 = _sm100_gather_wgrad_direct.bind((x, idx_i64, dy, offsets_oob))
    base_g64 = bk_g64.config_spec.default_config().config
    cfg_cpa = bk_g64.config_spec.normalized_config(
        helion.Config.from_dict(
            base_g64
            | {
                "cute_ragged_k_sm100_mode": "cpasync",
                "cute_ragged_k_sm100_tile": "256x256",
                "cute_ragged_k_sm100_scheduler": "clc",
                "cute_ragged_k_sm100_swizzle": 2,
                "cute_ragged_k_sm100_raster_m": False,
            }
        )
    )
    out = bk_g64.compile_config(cfg_cpa)(x, idx_i64, dy, offsets_oob)
    torch.cuda.synchronize()
    assert not torch.isnan(out).any().item()
    assert out[1].abs().max().item() == 0.0
    torch.testing.assert_close(out, expected_i64, rtol=2e-2, atol=2e-2)

    # Exercise the Int32 async cp.async token-index prefetch path
    # (idx_async_prefetch) for both cpasync and tma_gather4 with negative,
    # >= src_rows, and partial non-64-multiple K tiles (offsets_oob).
    idx_i32_oob = idx_i32.clone()
    idx_i32_oob[5] = -3
    idx_i32_oob[17] = src_rows + 7
    expected_i32 = _ref_gathered(idx_i32_oob, offsets_oob)
    bk_g32 = _sm100_gather_wgrad_direct.bind((x, idx_i32_oob, dy, offsets_oob))
    base_g32 = bk_g32.config_spec.default_config().config
    for a_mode in ("cpasync", "tma_gather4"):
        cfg_i32 = bk_g32.config_spec.normalized_config(
            helion.Config.from_dict(
                base_g32
                | {
                    "cute_ragged_k_sm100_mode": a_mode,
                    "cute_ragged_k_sm100_tile": "256x256",
                    "cute_ragged_k_sm100_scheduler": "clc",
                    "cute_ragged_k_sm100_swizzle": 2,
                    "cute_ragged_k_sm100_raster_m": False,
                }
            )
        )
        out_i32 = bk_g32.compile_config(cfg_i32)(x, idx_i32_oob, dy, offsets_oob)
        torch.cuda.synchronize()
        assert not torch.isnan(out_i32).any().item()
        assert out_i32[1].abs().max().item() == 0.0
        torch.testing.assert_close(out_i32, expected_i32, rtol=2e-2, atol=2e-2)

    # Unequal operand rows (lhs_rows=128 < rhs_rows=256) with end=256 > lhs_rows:
    # legacy hl.tile(count) _row_contraction under SM100 mode must keep rows
    # 0..127 (exact 128.0 on finite cols), propagate NaN from b_long[128, 0]
    # via zero-filled A (matching ordinary and legacy lowerings), and still
    # enforce the caller-provided output alias and launch-arg guards.
    a_short = torch.ones((128, 512), dtype=torch.bfloat16, device=DEVICE)
    b_long = torch.ones((256, 512), dtype=torch.bfloat16, device=DEVICE)
    b_long[128, 0] = float("nan")
    offs_unequal = torch.tensor([0, 256, 256], dtype=torch.int32, device=DEVICE)
    out_unequal = torch.empty((2, 512, 512), dtype=torch.bfloat16, device=DEVICE)
    bk_leg = _row_contraction.bind((a_short, b_long, offs_unequal, out_unequal))
    cfg_leg = bk_leg.config_spec.normalized_config(
        helion.Config.from_dict(
            bk_leg.config_spec.default_config().config
            | {
                "cute_ragged_k_sm100_mode": "tma",
                "cute_ragged_k_sm100_tile": "256x256",
            }
        )
    )
    fn_leg = bk_leg.compile_config(cfg_leg)
    fn_leg(a_short, b_long, offs_unequal, out_unequal)
    torch.cuda.synchronize()
    assert torch.isnan(out_unequal[0, :, 0]).all().item()
    assert torch.equal(
        out_unequal[0, :, 1:],
        torch.full((512, 511), 128.0, dtype=torch.bfloat16, device=DEVICE),
    )
    assert out_unequal[1].abs().max().item() == 0.0
    with pytest.raises(BackendUnsupported, match="alias"):
        fn_leg(out_unequal[0, :128], b_long, offs_unequal, out_unequal)
    # Reusing the compiled kernel with a wrapped operand under 128 KiB or a
    # changed (groups, m, n) shape is refused at launch time before building
    # descriptors.
    a_too_short = torch.ones((32, 512), dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(BackendUnsupported, match="128 KiB"):
        fn_leg(a_too_short, b_long, offs_unequal, out_unequal)
    a_m384 = torch.ones((256, 384), dtype=torch.bfloat16, device=DEVICE)
    out_m384 = torch.empty((2, 384, 512), dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(BackendUnsupported, match="compiled width 512"):
        fn_leg(a_m384, b_long, offs_unequal, out_m384)


@pytest.mark.cuda
@pytest.mark.slow
def test_ragged_k_sm100_gather4_fp16_uvm_slow_cuda() -> None:
    """Extended SM100 ragged-K GPU matrix: 2-CTA ``tma_gather4`` (256x512),
    1-CTA ``cpasync`` (128x256), and fp16 unpadded-offsets 128x128 static + UVM
    past-end page-touch check."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    torch.manual_seed(17)
    groups, hidden, columns, src_rows = 4, 384, 512, 512
    counts = [260, 0, 130, 64]
    total_slots = sum(counts)
    offsets_list = [0]
    for count in counts:
        offsets_list.append(offsets_list[-1] + count)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=DEVICE)
    offsets_nozero = offsets[1:].contiguous()
    offsets_oob = torch.tensor(
        [0, 260, 260, 390, total_slots + 64], dtype=torch.int64, device=DEVICE
    )
    x = (torch.randn((src_rows, hidden), dtype=torch.float32, device=DEVICE) * 0.25).to(
        torch.bfloat16
    )
    x[0].fill_(float("nan"))
    idx_i32 = torch.randint(
        1, src_rows, (total_slots,), dtype=torch.int32, device=DEVICE
    )
    idx_i64 = idx_i32.to(torch.int64)
    idx_i64[5] = -7
    idx_i64[70] = 1 << 32
    idx_i64[260] = src_rows + 3
    dy = (
        torch.randn((total_slots, columns), dtype=torch.float32, device=DEVICE) * 0.25
    ).to(torch.bfloat16)

    def _ref_gathered(idx_t: torch.Tensor, offs_t: torch.Tensor) -> torch.Tensor:
        ref = torch.zeros(
            (groups, hidden, columns), dtype=torch.bfloat16, device=DEVICE
        )
        for g in range(groups):
            s0 = max(0, min(int(offs_t[g]), total_slots))
            s1 = max(0, min(int(offs_t[g + 1]), total_slots))
            if s1 > s0:
                tok = idx_t[s0:s1]
                valid = (tok >= 0) & (tok < src_rows)
                safe_tok = torch.where(valid, tok, torch.zeros_like(tok))
                rows_x = torch.where(
                    valid[:, None], x[safe_tok].float(), torch.zeros(1, device=DEVICE)
                )
                ref[g] = (rows_x.T @ dy[s0:s1].float()).to(torch.bfloat16)
        return ref

    expected_i64 = _ref_gathered(idx_i64, offsets_oob)
    bk_g64 = _sm100_gather_wgrad_direct.bind((x, idx_i64, dy, offsets_oob))
    base_g64 = bk_g64.config_spec.default_config().config
    for mode, tile, sched, swz, rm in (
        ("tma_gather4", "256x512", "clc", 1, True),
        ("cpasync", "128x256", "clc", 2, False),
    ):
        cfg = bk_g64.config_spec.normalized_config(
            helion.Config.from_dict(
                base_g64
                | {
                    "cute_ragged_k_sm100_mode": mode,
                    "cute_ragged_k_sm100_tile": tile,
                    "cute_ragged_k_sm100_scheduler": sched,
                    "cute_ragged_k_sm100_swizzle": swz,
                    "cute_ragged_k_sm100_raster_m": rm,
                }
            )
        )
        out = bk_g64.compile_config(cfg)(x, idx_i64, dy, offsets_oob)
        torch.cuda.synchronize()
        assert not torch.isnan(out).any().item()
        assert out[1].abs().max().item() == 0.0
        torch.testing.assert_close(out, expected_i64, rtol=2e-2, atol=2e-2)

    # fp16 + offsets without leading zero + 1-CTA 128x128 static + UVM page-touch
    # check on a wrapped operand ending right at a UVM block boundary.
    xg_f16 = x[idx_i32].to(torch.float16)
    dy_f16 = dy.to(torch.float16)
    expected_f16 = _ref_gathered(idx_i32, offsets).to(torch.float16)
    with tensor_at_block_end(
        (total_slots, columns), torch.float16, margin_blocks=_SCENE_MARGIN_BLOCKS
    ) as operand:
        operand.write(dy_f16.cpu())
        dy_edge = operand.tensor
        bk_nz = _sm100_grouped_wgrad_nozero.bind((xg_f16, dy_edge, offsets_nozero))
        cfg_nz = bk_nz.config_spec.normalized_config(
            helion.Config.from_dict(
                bk_nz.config_spec.default_config().config
                | {
                    "cute_ragged_k_sm100_mode": "tma",
                    "cute_ragged_k_sm100_tile": "128x128",
                    "cute_ragged_k_sm100_scheduler": "static",
                }
            )
        )
        fn_nz = bk_nz.compile_config(cfg_nz)
        # Warm once before resetting page touches, then check zero past-end reads.
        fn_nz(xg_f16, dy_edge, offsets_nozero)
        torch.cuda.synchronize()
        operand.reset()
        out_nz = fn_nz(xg_f16, dy_edge, offsets_nozero)
        torch.cuda.synchronize()
        touches = operand.touches()
    assert not torch.isnan(out_nz).any().item()
    assert out_nz[1].abs().max().item() == 0.0
    torch.testing.assert_close(out_nz, expected_f16, rtol=1e-2, atol=1e-2)
    touches.require_inside("dy")
