"""``Config.reduction_splits``: a row reduction split across programs, bound
on CPU against a modelled ROCm target (the GPU checks of the results are
``test_amd_cdna.TestReductionSplits``)."""

from __future__ import annotations

import ast
import contextlib
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.generate_ast import generate_ast
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("checks generated Triton code"),
    skipUnlessBackends(["triton"]),
]

# The CU count of an MI350.
_NUM_SM = 256


@contextlib.contextmanager
def _rocm(enabled: bool = True) -> Generator[None, None, None]:
    with (
        cpu_render_target(),
        patch("helion._compat._is_hip", return_value=enabled),
        # Binding here must not populate the device probes' process caches.
        patch("helion._compat._amd_base_arch", return_value=None),
        patch("helion._compat._is_amd_cdna", return_value=False),
    ):
        yield


def _bind(kernel: object, *args: object) -> helion.runtime.kernel.BoundKernel:
    return cpu_bind(
        kernel,  # pyrefly: ignore[bad-argument-type]
        args,
        num_sm=_NUM_SM,
        is_hip=_compat.is_hip(),
    )


@helion.kernel(backend="triton", static_shapes=True)
def _sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    narrow = (torch.bool, torch.int8)
    out = torch.empty(
        [m], dtype=torch.int32 if x.dtype in narrow else x.dtype, device=x.device
    )
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _amax(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amax(x[tile_m, :], -1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _weighted_sum_to_half(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = (x[tile_m, :] * w[:] + 1.0).sum(-1).to(torch.float16)
    return out


# Kernels the option does not apply to: each differs from ``_sum`` in one
# thing the split cannot take.
@helion.kernel(backend="triton", static_shapes=True)
def _mean(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].mean(-1)  # a scale after the sum
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_and_max(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        out[tile_m] = row.sum(-1) + torch.amax(row, -1)  # two reductions
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _centered_sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        out[tile_m] = (row - torch.amax(row, -1, keepdim=True)).sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _masked_sum(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = hl.load(x, [tile_m, slice(None)], extra_mask=keep[tile_m, None])
        out[tile_m] = row.sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_into_column(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    for tile_m in hl.tile(m):
        out[tile_m, 0] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_into_longer(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.zeros([m + 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_from_one(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(1, m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_and_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    first = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
        first[tile_m] = x[tile_m, 0]  # a second store
    return out, first


@helion.kernel(backend="triton", static_shapes=True)
def _sum_to_int(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)  # a float sum cast to int
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _sum_dynamic(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)  # a row of a dynamic length
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_broadcasts(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        # No load reads [m, n] rows: the workspace could pass the inputs.
        out[tile_m] = (a[tile_m, None] + b[None, :]).sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_broadcast_row(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(out.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)  # x is [1, n]: one row for all
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_2d_grid(x: torch.Tensor) -> torch.Tensor:
    b, m, _ = x.shape
    out = torch.empty([b, m], dtype=x.dtype, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        out[tile_b, tile_m] = x[tile_b, tile_m, :].sum(-1)
    return out


_INELIGIBLE = [
    (_mean, (torch.empty(4, 4096),)),
    (_sum_and_max, (torch.empty(4, 4096),)),
    (_centered_sum, (torch.empty(4, 4096),)),
    (_masked_sum, (torch.empty(4, 4096), torch.empty(4, dtype=torch.bool))),
    (_sum_into_column, (torch.empty(4, 4096), torch.empty(4, 2))),
    (_sum_from_one, (torch.empty(4, 4096),)),
    (_sum_and_copy, (torch.empty(4, 4096),)),
    (_sum_2d_grid, (torch.empty(2, 4, 4096),)),
]

# Kernels of the pattern's structure whose binding's extents or dtypes the
# split cannot take: they have the field (1 alone) and ignore the option.
_UNSPLITTABLE = [
    (_sum_into_longer, (torch.empty(4, 4096),)),
    (_sum_to_int, (torch.empty(4, 4096),)),
    (_sum_of_broadcasts, (torch.empty(8), torch.empty(4096))),
    (_sum_of_broadcast_row, (torch.empty(1, 4096), torch.empty(8))),
    (_sum_dynamic, (torch.empty(4, 4096),)),
]


def _lines(code: str, needle: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if needle in line]


def test_persistent_split_stores_partials_and_sums_them_after_the_launch() -> None:
    with _rocm():
        bound = _bind(_sum, torch.empty(1, 100000))
        code = bound.to_code(
            helion.Config(
                block_sizes=[1], reduction_loops=[None], reduction_splits=[64]
            )
        )
    # Chunks of next_power_of_2(cdiv(100000, 64)) = 2048 elements: 49 of them
    # cover the row, the last one masked past it, so 49 programs run.
    assert "_RDIM_SIZE_1 = 2048" in code
    assert _lines(code, "pid_rsplit =") == ["pid_rsplit = tl.program_id(1)"]
    assert "rsplit_offset_1 = pid_rsplit * _RDIM_SIZE_1" in code
    assert (
        "indices_1 = rsplit_offset_1 + tl.arange(0, _RDIM_SIZE_1).to(tl.int32)" in code
    )
    assert "mask_1 = indices_1 < 100000" in code
    assert _lines(code, "tl.store(") == [
        "tl.store(rsplit_workspace + (indices_0 * 49 + pid_rsplit), rsplit_partial, None)"
    ]
    assert (
        "_rsplit_workspace = torch.empty((1, 49), dtype=torch.float32, "
        "device=out.device)"
    ) in code
    assert "_launcher(_helion__sum, (1, 49), x, _rsplit_workspace," in code
    # fp32 partials of an fp32 sum: one reduction into the output, which it
    # writes whether or not the output requires grad.
    assert _lines(code, "_rsplit_workspace, -1") == [
        "torch.sum(_rsplit_workspace, -1, out=out.detach())"
    ]


def test_looped_split_walks_whole_blocks_of_its_chunk() -> None:
    with _rocm():
        bound = _bind(_sum, torch.empty(4, 100003, dtype=torch.float16))
        code = bound.to_code(
            helion.Config(block_sizes=[2], reduction_loops=[512], reduction_splits=[8])
        )
    # Chunks of cdiv(cdiv(100003, 8), 512) * 512 = 12800 elements.
    assert "rsplit_begin_1 = pid_rsplit * 12800" in code
    assert (
        "for roffset_1 in tl.range(rsplit_begin_1, "
        "rsplit_begin_1 + tl.minimum(12800, 100003 - rsplit_begin_1), "
        "_REDUCTION_BLOCK_1):"
    ) in code
    assert "mask_1 = rindex_1 < 100003" in code
    # The fp16 sum accumulates in fp32; its fp32 partials are cast once.
    assert "rsplit_partial = tl.sum(sum_1_acc.to(tl.float32), 1)" in code
    assert _lines(code, "tl.store(") == [
        "tl.store(rsplit_workspace + (indices_0 * 8 + pid_rsplit), rsplit_partial, None)"
    ]
    assert "_launcher(_helion__sum, (2, 8)," in code
    assert _lines(code, "_rsplit_workspace, -1") == [
        "out.detach().copy_(torch.sum(_rsplit_workspace, -1))"
    ]


def test_integer_sum_keeps_int64_partials() -> None:
    with _rocm():
        bound = _bind(_sum, torch.empty(3, 5000, dtype=torch.int8))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[4]))
    # Chunks of 2048 elements: three programs cover the 5000 of the row.
    assert "torch.empty((3, 3), dtype=torch.int64, device=out.device)" in code
    assert _lines(code, "_rsplit_workspace, -1") == [
        "out.detach().copy_(torch.sum(_rsplit_workspace, -1))"
    ]


def test_cast_of_the_sum_is_applied_after_the_partials_are_combined() -> None:
    with _rocm():
        bound = _bind(
            _weighted_sum_to_half,
            torch.empty(2, 3000),
            torch.empty(3000),
        )
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[4]))
    assert _lines(code, "_rsplit_workspace, -1") == [
        "out.detach().copy_(torch.sum(_rsplit_workspace, -1).to(torch.float16))"
    ]


def test_static_amax_combines_with_amax() -> None:
    with _rocm():
        bound = _bind(_amax, torch.empty(5, 3000, dtype=torch.bfloat16))
        code = bound.to_code(
            helion.Config(block_sizes=[1], reduction_loops=[64], reduction_splits=[16])
        )
    # Chunks of cdiv(cdiv(3000, 16), 64) * 64 = 192 elements: the last of
    # the 16 programs reduces the 120 left.
    assert "rsplit_begin_1 = pid_rsplit * 192" in code
    assert "_launcher(_helion__amax, (5, 16)," in code
    assert "rsplit_partial = helion_triton_helpers.max_propagate_nan(amax_acc, 1)" in (
        code
    )
    assert _lines(code, "_rsplit_workspace, -1") == [
        "out.detach().copy_(torch.amax(_rsplit_workspace, -1))"
    ]


def test_splits_past_the_row_length_are_clamped() -> None:
    # No more programs than elements: 7, of one element each.
    with _rocm():
        bound = _bind(_sum, torch.empty(1, 7))
        code = bound.to_code(
            helion.Config(
                block_sizes=[1], reduction_loops=[None], reduction_splits=[64]
            )
        )
    assert "_RDIM_SIZE_1 = 1" in code
    assert "rsplit_offset_1 = pid_rsplit * _RDIM_SIZE_1" in code
    assert "torch.empty((1, 7), dtype=torch.float32, device=out.device)" in code
    assert "_launcher(_helion__sum, (1, 7)," in code


def test_programs_past_the_row_are_not_launched() -> None:
    # Chunks of whole 131072-element loop blocks: two cover the row, and the
    # other 32766 of the 32768 programs asked for would start past it (past
    # int32 too, from the 16384th on).
    with _rocm():
        bound = _bind(_sum, torch.empty(1, 262144))
        code = bound.to_code(
            helion.Config(
                block_sizes=[1], reduction_loops=[131072], reduction_splits=[32768]
            )
        )
    assert "rsplit_begin_1 = pid_rsplit * 131072" in code
    assert "_launcher(_helion__sum, (1, 2)," in code
    assert "torch.empty((1, 2), dtype=torch.float32, device=out.device)" in code


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_long_rows(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 1 << 32)  # rows past int32, which the argument chose
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True, index_dtype=torch.uint32)
def _sum_of_long_rows_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)  # within uint32, past the int32 program id
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def test_chunks_of_rows_past_the_index_dtype_start_in_int64() -> None:
    config = helion.Config(
        block_sizes=[1], reduction_loops=[256], reduction_splits=[32768]
    )
    with _rocm():
        code = _bind(_sum_of_long_rows, torch.empty(2, 1)).to_code(config)
        unsigned = _bind(_sum_of_long_rows_uint32, torch.empty(2, 1)).to_code(config)
    for rendered, chunk in ((code, 131072), (unsigned, 98304)):
        assert _lines(rendered, "pid_rsplit =") == [
            "pid_rsplit = tl.program_id(1).to(tl.int64)"
        ]
        assert f"rsplit_begin_1 = pid_rsplit * {chunk}" in rendered


def test_bindings_of_a_dynamic_kernel_share_the_search_space() -> None:
    # A row length that one binding fixes (mark_static) and another leaves
    # symbolic: the same fingerprint, and only the first splits.
    marked = torch.empty(4, 4096)
    torch._dynamo.mark_static(marked, 1)
    with _rocm():
        static = _bind(_sum_dynamic, marked)
        dynamic = _bind(_sum_dynamic, torch.empty(4, 4096))
        assert static.config_spec.structural_fingerprint() == (
            dynamic.config_spec.structural_fingerprint()
        )
        config = helion.Config(block_sizes=[1], reduction_splits=[4])
        assert "rsplit" in static.to_code(config)
        assert "rsplit" not in dynamic.to_code(config)


@helion.kernel(backend="triton", static_shapes=True)
def _sum_with_workspace_name(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    _rsplit_workspace = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        _rsplit_workspace[tile_m] = x[tile_m, :].sum(-1)
    return _rsplit_workspace


def test_workspace_does_not_rebind_a_host_name() -> None:
    with _rocm():
        bound = _bind(_sum_with_workspace_name, torch.empty(1, 4096))
        code = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[4]))
    (allocation,) = _lines(code, "dtype=torch.float32, device=_rsplit_workspace")
    workspace = allocation.split(" = ")[0]
    assert workspace != "_rsplit_workspace"
    assert _lines(code, f"{workspace}, -1") == [
        f"torch.sum({workspace}, -1, out=_rsplit_workspace.detach())"
    ]


@helion.kernel(backend="triton", static_shapes=True)
def _sum_tunable_rows(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    w = hl.register_tunable("w", PowerOfTwoFragment(1, 4, 1))
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m, block_size=2 * w):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def test_fused_pass_rolls_the_split_chunk_instead() -> None:
    # Under Inductor's store transform (a fused epilogue) the kernel stores
    # its own results: no split, and the persistent reduction, which held a
    # chunk of 16384 of the 2^21 elements per program, rolls by that chunk
    # (a persistent tile of the whole row would pass Triton's 2^20 elements);
    # a chunk of one element rolls by two, the smallest loop block, and one
    # of two by two.
    def store_as_is(
        state: object,
        tensor: object,
        subscript: object,
        value: object,
        extra_mask: object,
        cache_modifier: object,
        codegen_store: Callable[..., ast.AST],
    ) -> ast.AST:
        return codegen_store(
            state, tensor, subscript, value, extra_mask, cache_modifier
        )

    codes = []
    with _rocm():
        for x, block, split, chunk in (
            (torch.empty(1, 1 << 21), 1, 128, 16384),
            (torch.empty(64, 32768), 64, 32768, 2),
            (torch.empty(1, 16).expand(1 << 18, -1), 1 << 18, 8, 2),
            # A one-row tile, whatever the block size the config names.
            (torch.empty(1, 1 << 20), 4, 2, 1 << 19),
        ):
            bound = _bind(_sum, x)
            config = bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[block],
                    reduction_loops=[None],
                    reduction_splits=[split],
                )
            )
            assert "rsplit" in bound.to_code(config)
            with bound.env:
                module = generate_ast(
                    bound.host_function,  # pyrefly: ignore[bad-argument-type]
                    config,
                    emit_repro_caller=False,
                    store_transform=store_as_is,
                )
            codes.append((ast.unparse(module), chunk))
    for code, chunk in codes:
        assert "rsplit" not in code
        assert "tl.program_id(1)" not in code
        assert f"_REDUCTION_BLOCK_1 = {chunk}" in code
    # A root tile as wide as a tunable sets: 4 rows by loops of 2048.
    with _rocm():
        bound = _bind(_sum_tunable_rows, torch.empty(16, 4096))
        config = bound.config_spec.normalized_config(
            helion.Config(
                block_sizes=[], reduction_loops=[None], reduction_splits=[2], w=2
            )
        )
        assert "rsplit" in bound.to_code(config)
        with bound.env:
            code = ast.unparse(
                generate_ast(
                    bound.host_function,  # pyrefly: ignore[bad-argument-type]
                    config,
                    emit_repro_caller=False,
                    store_transform=store_as_is,
                )
            )
    assert "rsplit" not in code
    assert "_REDUCTION_BLOCK_1 = 2048" in code
    # 2^20 rows of one-element chunks: no unsplit tile holds them.
    with _rocm():
        bound = _bind(_sum, torch.empty(1, 2).expand(1 << 20, -1))
        config = bound.config_spec.normalized_config(
            helion.Config(
                block_sizes=[1 << 20], reduction_loops=[None], reduction_splits=[2]
            )
        )
        assert "rsplit" in bound.to_code(config)
        with bound.env, pytest.raises(InvalidConfig, match="no tile of 1048576 rows"):
            generate_ast(
                bound.host_function,  # pyrefly: ignore[bad-argument-type]
                config,
                emit_repro_caller=False,
                store_transform=store_as_is,
            )


def test_config_without_the_option_keeps_the_unsplit_code() -> None:
    # Configs saved before the option existed lower as they did then, and an
    # explicit 1 is the same config.
    base = {"block_sizes": [1], "reduction_loops": [4096], "num_warps": 8}
    with _rocm():
        bound = _bind(_sum, torch.empty(1, 1 << 21))
        normalized = bound.config_spec.normalized_config(
            helion.Config(**base, reduction_splits=[1])
        )
        assert "reduction_splits" not in normalized.config
        old = bound.to_code(helion.Config(**base))
        explicit = bound.to_code(helion.Config(**base, reduction_splits=[1]))
        default = bound.to_code(bound.config_spec.default_config())
    assert old == explicit
    assert "tl.program_id(1)" not in old
    assert "rsplit" not in old
    assert "rsplit" not in default


# One axis: each kernel is another condition of the pattern that the split
# needs (``reduction_split.analyze_reduction_split``); each binds once, on CPU.
@pytest.mark.parametrize(
    ("kernel", "args"), _INELIGIBLE, ids=[k.name for k, _ in _INELIGIBLE]
)
def test_kernels_outside_the_pattern_ignore_the_option(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> None:
    with _rocm():
        bound = _bind(kernel, *args)
        spec = bound.config_spec
        assert len(spec.reduction_splits) == 0
        assert "reduction_splits" not in spec._flat_fields()
        config = spec.default_config()
        split = helion.Config(**config.config, reduction_splits=[4])
        assert "reduction_splits" not in spec.normalized_config(split).config
        assert bound.to_code(split) == bound.to_code(config)


@pytest.mark.parametrize(
    ("kernel", "args"), _UNSPLITTABLE, ids=[k.name for k, _ in _UNSPLITTABLE]
)
def test_bindings_the_split_cannot_take_ignore_the_option(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> None:
    with _rocm():
        bound = _bind(kernel, *args)
        spec = bound.config_spec
        assert not spec.searches_reduction_splits()
        fragment = spec.reduction_splits[0]._fragment(spec)
        assert (fragment.low, fragment.high) == (1, 1)
        config = spec.default_config()
        split = helion.Config(**config.config, reduction_splits=[4])
        assert "reduction_splits" not in spec.normalized_config(split).config
        assert bound.to_code(split) == bound.to_code(config)


@helion.kernel(backend="triton", static_shapes=True)
def _sum_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def test_shapes_on_both_sides_of_the_conditions_share_the_search_space() -> None:
    # autotune_multi tunes shapes together whose search spaces have one
    # structure: an output as long as the rows, which splits, and one row
    # longer, which does not, have the same fingerprint.
    with _rocm():
        fits = _bind(_sum_into, torch.empty(4, 4096), torch.empty(4))
        longer = _bind(_sum_into, torch.empty(4, 4096), torch.empty(5))
        assert fits.config_spec.structural_fingerprint() == (
            longer.config_spec.structural_fingerprint()
        )
        config = helion.Config(block_sizes=[1], reduction_splits=[4])
        assert "rsplit" in fits.to_code(config)
        assert "rsplit" not in longer.to_code(config)


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_expanded_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, b.size(0))
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = (x[tile_m, :] + b[None, :]).sum(-1)
    return out


def test_workspace_offsets_widen_past_the_index_dtype() -> None:
    # The arguments choose int32; the 65537 x 32768 partials do not fit it.
    with _rocm():
        bound = _bind(_sum_of_expanded_rows, torch.empty(65537, 1), torch.empty(32768))
        wide = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[32768]))
        narrow = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[4]))
    assert _lines(wide, "tl.store(") == [
        (
            "tl.store(rsplit_workspace + (indices_0.to(tl.int64) * 32768 "
            "+ pid_rsplit), rsplit_partial, None)"
        )
    ]
    assert _lines(narrow, "tl.store(") == [
        "tl.store(rsplit_workspace + (indices_0 * 4 + pid_rsplit), rsplit_partial, None)"
    ]


def test_option_is_rocm_only() -> None:
    with _rocm(enabled=False):
        bound = _bind(_sum, torch.empty(1, 1 << 16))
        assert not bound.config_spec.supports_config_key("reduction_splits")
        assert "reduction_splits" not in bound.config_spec._flat_fields()
        with pytest.raises(InvalidConfig, match="reduction_splits"):
            bound.config_spec.normalized_config(
                helion.Config(block_sizes=[1], reduction_splits=[4])
            )


def test_invalid_splits_are_rejected() -> None:
    with _rocm():
        spec = _bind(_sum, torch.empty(1, 1 << 16)).config_spec
        for bad in ([3], [65536], [4, 4]):
            with pytest.raises(InvalidConfig, match="reduction_splits"):
                spec.normalized_config(
                    helion.Config(block_sizes=[1], reduction_splits=bad)
                )


def test_search_space_and_seeds() -> None:
    with _rocm():
        long_row = _bind(_sum, torch.empty(1, 1 << 21))
        rows = _bind(_sum, torch.empty(4, 1 << 19))
    # Up to 8 programs per CU, of 256 elements of the row at least.
    bounds = []
    for bound in (long_row, rows):
        assert bound.config_spec.searches_reduction_splits()
        fragment = bound.config_spec.reduction_splits[0]._fragment(bound.config_spec)
        assert isinstance(fragment, PowerOfTwoFragment)
        assert (fragment.low, fragment.default_val) == (1, 1)
        bounds.append(fragment.high)
    assert bounds == [2048, 512]
    assert long_row.config_spec._flat_fields()["reduction_splits"] is (
        long_row.config_spec.reduction_splits
    )
    # About two programs per CU, at least 1024 elements each, and a quarter
    # of that.
    seeds = long_row.config_spec.compiler_seed_configs
    assert [(c.reduction_splits, c.reduction_loops) for c in seeds[-2:]] == [
        ([512], [None]),
        ([128], [None]),
    ]
    assert "triton_reduction_split" in long_row.config_spec.autotuner_heuristics
    assert rows.config_spec.compiler_seed_configs[-2].reduction_splits == [128]
    # The default config does not split.
    assert "reduction_splits" not in long_row.config_spec.default_config().config


# One axis: each kernel misses one condition of the search (rows read for at
# least 2 MiB, fewer than 8 rows per CU), and binds once, on CPU.
_UNSEARCHED = {
    # 512 KiB rows of fp32, 1 MiB of bf16: the host step would cost an eager
    # call more than the split saves.
    "short_fp32_rows": torch.empty(4, 131072),
    "short_bf16_rows": torch.empty(1, 1 << 19, dtype=torch.bfloat16),
    "rows_of_4096": torch.empty(512, 4096),
    # 2 MiB rows, but 8 of them per CU already (a broadcast view: no memory).
    "many_long_rows": torch.empty(1, 1 << 19).expand(8 * _NUM_SM, -1),
}


@pytest.mark.parametrize("x", _UNSEARCHED.values(), ids=_UNSEARCHED.keys())
def test_rows_the_search_leaves_unsplit_take_an_explicit_split(
    x: torch.Tensor,
) -> None:
    with _rocm():
        bound = _bind(_sum, x)
        searched = _bind(_sum, torch.empty(1, 1 << 21))
        spec = bound.config_spec
        # The field holds 1 alone, and nothing seeds a split.
        assert not spec.searches_reduction_splits()
        fragment = spec.reduction_splits[0]._fragment(spec)
        assert (fragment.low, fragment.high) == (1, 1)
        assert "triton_reduction_split" not in spec.autotuner_heuristics
        assert "reduction_splits" not in spec.default_config().config
        # The search space has the structure it has where the search splits,
        # as autotune_multi requires of the shapes it tunes together.
        assert spec.structural_fingerprint() == (
            searched.config_spec.structural_fingerprint()
        )
        # A config that sets it splits all the same.
        config = helion.Config(block_sizes=[1], reduction_splits=[4])
        assert spec.normalized_config(config).config["reduction_splits"] == [4]
        code = bound.to_code(config)
    assert _lines(code, "pid_rsplit =") == ["pid_rsplit = tl.program_id(1)"]
    assert "_rsplit_workspace, -1" in code


@helion.kernel(backend="triton", static_shapes=True, index_dtype=torch.int8)
def _sum_of_an_allocated_table(x: torch.Tensor) -> torch.Tensor:
    # The bind compares only the arguments' element counts with the index
    # dtype, so a table that the kernel allocates can be wider than it.
    table = torch.arange(4 * 512, dtype=torch.float32, device=x.device).reshape(4, 512)
    out = torch.empty([4], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(table.size(0)):
        out[tile_m] = table[tile_m, :].sum(-1)
    return out


def test_split_chunks_take_int32_positions_under_a_narrow_index_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two chunks of 256 elements under int8: their positions take int32, as
    # under every 8- or 16-bit index dtype.  In int8, lanes 128 to 255 of
    # each chunk read the 128 elements before it.
    x = torch.zeros(1, 32, dtype=torch.int32)
    with _rocm():
        bound = _bind(_sum_of_an_allocated_table, x)
        code = bound.to_code(
            helion.Config(block_sizes=[4], reduction_loops=[None], reduction_splits=[2])
        )
    assert (
        "indices_1 = rsplit_offset_1 + tl.arange(0, _RDIM_SIZE_1).to(tl.int32)" in code
    )
    out = interpret_triton_selection(code, (x,), tmp_path / "kernel.py", monkeypatch)
    table = torch.arange(4 * 512, dtype=torch.float32).reshape(4, 512)
    torch.testing.assert_close(out, table.sum(-1), rtol=0, atol=0)
