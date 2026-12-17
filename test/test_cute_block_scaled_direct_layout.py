from __future__ import annotations

import ast
import re
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion import exc
from helion._compiler.cute.block_scaled_fused import fused_geometry
from helion._compiler.cute.block_scaled_fused_layout import contiguous_scale_prefix
from helion._compiler.cute.block_scaled_fused_layout import direct_or_transposed_mode
from helion._compiler.cute.block_scaled_fused_layout import has_blocked_scales
from helion._compiler.cute.block_scaled_prepare import preparation_source
from helion._compiler.cute.mxfp8_prepare import blocked_scale_position
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan as _wrapper_plan
from helion._testing.cute_nvfp4 import fused_plan as _fused_plan
import helion.language as hl
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.launcher import _copy_strided_reads
from helion.runtime.cute.launcher import _cute_stage_under_aligned_operands

pytestmark = pytest.mark.cpu_only


def test_geometry_requires_the_plain_affine_recipes() -> None:
    direct = tuple(
        f"(cutlass.Int64(cutlass.Int32(row)) * 512 + cutlass.Int64(cutlass.Int32(group)) * 8 + cutlass.Int64({b}) * 1)"
        for b in range(8)
    )
    transposed = tuple(
        f"(cutlass.Int64(cutlass.Int32(group)) * 2048 + cutlass.Int64({b}) * 256 + cutlass.Int64(cutlass.Int32(row)) * 1)"
        for b in range(8)
    )
    swizzled = (
        "(cutlass.Int64(cutlass.Int32((cutlass.Int32((cutlass.Int32((cutlass.Int32(row) // 128)) * 16)) "
        "+ cutlass.Int32((cutlass.Int32(group) // 4)))) * 512 + cutlass.Int32((cutlass.Int32(row) % 32)) * 16 "
        "+ cutlass.Int32((cutlass.Int32((cutlass.Int32(row) % 128)) // 32)) * 4 + cutlass.Int32(group) % 4) * 1)"
    )
    common = {
        "lhs_scale_address": swizzled,
        "rhs_scale_address": swizzled,
        "lhs_scale_span": 256 * 64,
        "rhs_scale_span": 256 * 64,
        "m": 200,
        "n": 256,
        "k": 1024,
        "bn": 128,
        "bk": 256,
        "cluster_m": 1,
    }
    assert fused_geometry(
        lhs_byte_addresses=direct, rhs_byte_addresses=transposed, **common
    ) == {"lhs": ("direct", 512), "rhs": ("transpose", 256)}
    # A plain (unswizzled) scale recipe is not the consumer's layout.
    plain = dict(
        common, lhs_scale_address="(cutlass.Int64(row) * 64 + cutlass.Int64(group))"
    )
    assert (
        fused_geometry(
            lhs_byte_addresses=direct, rhs_byte_addresses=transposed, **plain
        )
        is None
    )
    # The old finite samples missed the entire interior group 12. Even a
    # single shifted byte among the eight invalidates direct TMA geometry.
    interior = "((group % 13) // 12)"
    for overrides in (
        {"lhs_scale_address": f"({swizzled}) + {interior}"},
        {"rhs_byte_addresses": (*transposed[:-1], f"({transposed[-1]}) + {interior}")},
    ):
        assert (
            fused_geometry(
                **{
                    **common,
                    "lhs_byte_addresses": direct,
                    "rhs_byte_addresses": transposed,
                    **overrides,
                }
            )
            is None
        )
    # A scale span short of the padded extents.
    short = dict(common, rhs_scale_span=256 * 64 - 1)
    assert (
        fused_geometry(
            lhs_byte_addresses=direct, rhs_byte_addresses=transposed, **short
        )
        is None
    )


def test_under_aligned_direct_operand_preserves_descriptor_offsets() -> None:
    base = torch.arange(1024, dtype=torch.int64).to(torch.uint8)
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=[
            {
                "kind": "block_scaled_mma",
                "prepare": "fused",
                "lhs_idx": 0,
            }
        ]
    )
    # Disjoint rows with a real gap, and overlapping read-only windows
    # whose union is exactly one dense interval.
    for shape in ((4, 8, 8), (4, 8, 32)):
        view = base.as_strided(shape, (128 if shape[-1] == 8 else 64, 8, 1), 1)
        original = view.view(torch.float4_e2m1fn_x2)
        result = _cute_stage_under_aligned_operands(kernel, (original,))
        assert result is not None
        (copy,), backs = result
        assert isinstance(copy, torch.Tensor)
        assert not backs and copy.data_ptr() % 16 == 0
        assert copy.stride() == original.stride()
        assert torch.equal(copy.view(torch.uint8), view)
    # Verify the actual physical addresses of partially overlapping, gapped,
    # interlaced-but-disjoint, and broadcast source windows. Offsets 1 and 8
    # also exercise the aligned-qword case under the common wrapper ABI.
    for shape, strides, offset in (
        ((4, 8, 32), (128, 8, 1), 1),
        ((3, 2, 8), (16, 24, 1), 1),
        ((4, 16, 8), (128, 0, 1), 8),
    ):
        source = base.as_strided(shape, strides, offset)
        staged = _cute_stage_under_aligned_operands(kernel, (source,))
        assert staged is not None
        (copy,), backs = staged
        assert not backs and isinstance(copy, torch.Tensor)
        assert copy.data_ptr() % 16 == 0 and copy.stride() == source.stride()
        assert torch.equal(copy, source)


def test_only_the_contiguous_prefix_of_the_scale_view_is_visible() -> None:
    base = torch.zeros(2048, dtype=torch.uint8)
    for shape, strides, expected in (
        ((2, 512), (1024, 1), 512),
        ((512, 2), (1, 512), 1024),
        ((3, 512), (0, 1), 512),
        ((3, 512), (256, 1), 1024),
    ):
        t = base.as_strided(shape, strides)
        assert contiguous_scale_prefix(t, int) == expected
        wider = torch.zeros(2048, dtype=torch.float32).as_strided(shape, strides)
        assert contiguous_scale_prefix(wider, int) == expected


def test_linear_qword_alignment_and_original_2d_ownership() -> None:
    base = torch.arange(1024, dtype=torch.int64).to(torch.uint8)
    linear = {
        "kind": "block_scaled_mma",
        "lhs_idx": 0,
        "prepare": "linear",
        "lhs_qword_address": "row * 128",
    }
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[linear])
    eight = base.as_strided((4, 16, 8), (128, 0, 1), 8)
    assert eight.data_ptr() % 16 == 8
    assert _cute_stage_under_aligned_operands(kernel, (eight,)) is None
    one = base.as_strided(eight.shape, eight.stride(), 1)
    copied = _cute_stage_under_aligned_operands(kernel, (one,))
    assert copied is not None
    assert torch.equal(copied[0][0], one)

    # A fresh aligned input must not hide an alias to the original output.
    plan = {
        **linear,
        "rhs_idx": 1,
        "lhs_scale_idx": 2,
        "rhs_scale_idx": 3,
        "out_idx": 4,
    }
    original = (one, *(torch.empty(1) for _ in range(3)), base)
    with pytest.raises(exc.BackendUnsupported, match="alias|overlap"):
        _cute_stage_under_aligned_operands(
            SimpleNamespace(_helion_cute_wrapper_plans=[plan]), original
        )


def test_w4a4_sources_are_read_directly() -> None:
    """K-major activations, a row-contiguous weight and swizzled scales: the
    consumer takes the sources, no preparation kernel is emitted."""
    plan = _fused_plan((1024, 128, 1024))
    assert plan["prepare"] == "fused"
    assert plan["fused"] == {"lhs": ("direct", 1024), "rhs": ("transpose", 1024)}
    source = preparation_source(plan)
    assert "_prepare" not in source
    assert "_consumer.fused_entry(a, b, sa, sb, output, alpha, stream)" in source


def test_fused_falls_back_to_the_tiled_preparation() -> None:
    # Strides that are not multiples of 16 bytes (n = 9) cannot be TMA'd.
    plan = _fused_plan((7, 5, 9))
    assert plan["prepare"] == "tiled" and plan["fused"] is None
    # K padded to the K tile differs from the scale layout's padding.
    plan = _fused_plan((128, 5, 128))
    assert plan["prepare"] == "tiled" and plan["fused"] is None
    # The 2-CTA pair keeps the preparation kernel.
    plan = _fused_plan((1024, 128, 1024), cute_scaled_cluster_m=2)
    assert plan["prepare"] == "tiled" and plan["fused"] is None
    # A transposed 256-row N tile exceeds the TMA swizzle width, and 64 rows
    # by a 64-wide K tile leave the eight transform warps half idle.
    plan = _fused_plan(
        (1024, 128, 1024), cute_scaled_tile_n=256, cute_scaled_tile_k=128
    )
    assert plan["prepare"] == "tiled" and plan["fused"] is None
    plan = _fused_plan((1024, 128, 1024), cute_scaled_tile_k=64)
    assert plan["prepare"] == "tiled" and plan["fused"] is None
    plan = _fused_plan((1024, 128, 1024), cute_scaled_tile_n=128, cute_scaled_tile_k=64)
    assert plan["prepare"] == "fused"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_with_padding(
    a: torch.Tensor,
    b: torch.Tensor,
    lhs: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    for m, n in hl.tile((a.size(0), b.size(2))):
        acc = hl.zeros((m, n), dtype=torch.float32)
        for g in hl.tile(a.size(1)):
            mi = m.index[:, None]
            ni = n.index[None, :]
            gi = g.index[None, :]
            gj = g.index[:, None]
            x = lhs[
                ((mi // 128) * 1 + gi // 4) * 512
                + mi % 32 * 16
                + mi % 128 // 32 * 4
                + gi % 4
            ].to(torch.float32)
            y = right[
                0,
                ((ni // 128) * 1 + gj // 4) * 512
                + ni % 32 * 16
                + ni % 128 // 32 * 4
                + gj % 4,
            ].to(torch.float32)
            for j in hl.static_range(8):
                lo, hi = hl.float4_e2m1fn_x2_to_float32(a[m, g, j])
                u, v = hl.float4_e2m1fn_x2_to_float32(b[g, j, n])
                acc = acc + (
                    (
                        lo.unsqueeze(2) * u.unsqueeze(0)
                        + hi.unsqueeze(2) * v.unsqueeze(0)
                    )
                    * x.unsqueeze(2)
                    * y.unsqueeze(0)
                ).sum(1)
        out[m, n] = acc.to(torch.bfloat16)
    return out


def test_direct_rhs_requires_entire_physical_window_in_source_view() -> None:
    cfg = helion.Config(
        block_sizes=[64, 32, 2],
        num_threads=[4, 32, 1],
        pid_type="flat",
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=1,
        cute_scaled_tile_n=256,
        cute_scaled_tile_k=64,
        cute_scaled_stages=2,
    )
    row = 128
    for pitch, expected in ((512, "fused"), (1024, "tiled")):
        dtype = torch.float4_e2m1fn_x2
        rhs = torch.empty(1536, dtype=torch.float8_e4m3fn).as_strided(
            (2, 512), (pitch, 1)
        )
        args = (
            torch.empty(row, 4, 8, dtype=dtype),
            torch.empty(row, 4, 8, dtype=dtype).permute(1, 2, 0),
            torch.empty(512, dtype=torch.float8_e4m3fn),
            rhs,
            torch.empty(row, row, dtype=torch.bfloat16),
        )
        with cpu_target():
            plan = _wrapper_plan(cpu_bind(_scale_with_padding, args).to_code(cfg))
        assert plan["prepare"] == expected


def test_tma_pitch_has_a_real_hardware_upper_bound() -> None:

    for pitch in ((1 << 40) - 16, 1 << 40):
        direct = tuple(f"row*{pitch} + group*8 + {k}" for k in range(8))
        transposed = tuple(f"group*8*{pitch} + {k}*{pitch} + row" for k in range(8))
        for data, mode in ((direct, "direct"), (transposed, "transpose")):
            expected = (mode, pitch) if pitch < 1 << 40 else None
            assert direct_or_transposed_mode(data, 128, 4) == expected


@pytest.mark.parametrize(
    "shape,strides,max_copies",
    [((2, 4096, 16), (65536, 8, 1), 1), ((3, 4096, 8), (16, 24, 1), 3)],
)
def test_gapped_under_aligned_sources_use_the_small_staging_plan(
    shape, strides, max_copies
) -> None:

    class CountCopies(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.count += int(func is torch.ops.aten.copy_.default)
            return func(*args, **(kwargs or {}))

    source = torch.arange(100000, dtype=torch.int32).to(torch.uint8)
    dest = torch.full_like(source, 247)
    schema = shape, strides
    with CountCopies() as trace:
        _copy_strided_reads(dest.as_strided(*schema, 0), source.as_strided(*schema, 1))
    assert trace.count == max_copies
    expect = torch.full_like(source, 247)
    for idx in range(shape[0]):
        start = idx * strides[0]
        if strides[1] <= shape[2]:
            end = start + (shape[1] - 1) * strides[1] + shape[2]
            expect[start:end] = source[start + 1 : end + 1]
        else:
            # The three outer rows interleave independent runs of 8 bytes.
            for lane in range(shape[2]):
                off = start + lane
                end = off + strides[1] * shape[1]
                expect[off : end : strides[1]] = source[off + 1 : end + 1 : strides[1]]

    assert torch.equal(dest, expect)


@pytest.mark.parametrize("role", ["row_prefix", "row_multiplier", "post_multiplier"])
def test_original_factor_alias_is_checked_before_staging(role: str) -> None:
    source = torch.arange(256, dtype=torch.uint8)
    out = torch.empty(128)
    roles = (
        "lhs",
        "rhs",
        "lhs_scale",
        "rhs_scale",
        "row_prefix",
        "row_multiplier",
        "post_multiplier",
        "out",
    )
    args = [
        source[1:],
        torch.empty(32),
        torch.empty(32),
        torch.empty(32),
        torch.empty(4, dtype=torch.int64),
        torch.empty(8),
        torch.empty(1),
        out,
    ]
    plan = {
        **{name + "_idx": i for i, name in enumerate(roles)},
        "kind": "block_scaled_mma",
        "prepare": "fused",
    }
    args[roles.index(role)] = out.view(args[roles.index(role)].dtype)[:1]
    with pytest.raises(exc.BackendUnsupported, match="overlap|alias"):
        _cute_stage_under_aligned_operands(
            SimpleNamespace(_helion_cute_wrapper_plans=[plan]), tuple(args)
        )


@pytest.mark.parametrize(("dual_b", "role"), [(False, "lhs"), (True, "rhs1_scale")])
def test_replacing_a_block_scaled_read_checks_the_original_byte_span(
    dual_b: bool, role: str
) -> None:
    roles = ["lhs", "rhs", "lhs_scale", "rhs_scale", "out"]
    if dual_b:
        roles.extend(("rhs1", "rhs1_scale"))
    plan = {
        "kind": "block_scaled_mma",
        **{f"{name}_idx": i for i, name in enumerate(roles)},
    }
    if dual_b:
        plan.update(dual_b=True, prepare="fused")
    else:
        plan["format"] = "mxfp8"
    entry = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    args = [torch.arange(64, dtype=torch.uint8) for _ in roles]
    slot = roles.index(role)
    args[slot] = torch.arange(65, dtype=torch.uint8)[1:]
    guard = mma_dag_alias_guard(entry, tuple(args))
    assert guard is not None
    guard.check(tuple(args))
    staged = _cute_stage_under_aligned_operands(entry, tuple(args))
    assert staged is not None
    aligned = staged[0][slot]
    assert aligned.data_ptr() % 16 == 0 and torch.equal(aligned, args[slot])
    args[slot] = args[roles.index("out")]
    with pytest.raises(exc.BackendUnsupported, match="overlap|alias"):
        guard.check(tuple(args))


def test_equivalent_scale_swizzles_keep_direct_reads_but_not_an_interior_change() -> (
    None
):

    recipe = blocked_scale_position(0, "row", "group", 16)
    equivalent = recipe.replace("((row % 128) // 32)", "((row // 32) % 4)")
    assert equivalent != recipe
    for expression in (recipe, equivalent):
        assert has_blocked_scales(expression, 16384, 1024, 16)
        assert not has_blocked_scales(f"({expression}) + (row//384)%2", 16384, 1024, 16)
    # A comparison at sample points took this address for the blocked one:
    # the next byte for K groups 12 to 23 of 32, which no sample visited.
    wide = blocked_scale_position(0, "row", "group", 32)
    assert has_blocked_scales(wide, 32768, 1024, 32)
    assert not has_blocked_scales(f"({wide}) + (group//12)%2", 32769, 1024, 32)


@pytest.mark.parametrize("m,n", [(1, 128), (128, 1)])
def test_singleton_nvfp4_tma_coordinates_match_the_selected_descriptor(
    m, n, monkeypatch
):

    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    cpasync = pytest.importorskip("cutlass.cute.nvgpu.cpasync")
    driver = pytest.importorskip("cuda.bindings.driver")
    from cutlass.cutlass_dsl import CuTeDSL

    from helion._compiler.cute.block_scaled_runtime import Sm100BlockScaledGemm

    # The DSL read CUTE_DSL_ARCH when it was imported. Set afterwards, the
    # variable leaves the architecture to its lazy getter, which asks the
    # CUDA driver: without a device that answer takes 20 s or more (over two
    # minutes on a loaded machine), so set the getter's backing field.
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", "sm_100a")
    addresses = tuple(f"row*32 + group*8 + {i}" for i in range(8))
    scales = blocked_scale_position(0, "row", "group", 4)
    assert (
        fused_geometry(
            lhs_byte_addresses=addresses,
            rhs_byte_addresses=addresses,
            lhs_scale_address=scales,
            rhs_scale_address=scales,
            lhs_scale_span=512,
            rhs_scale_span=512,
            m=m,
            n=n,
            k=64,
            bn=128,
            bk=64,
            cluster_m=1,
        )
        is None
    )
    rows = []
    original = cpasync.tma_partition

    def observed(atom, *args, **kwargs):
        result = original(atom, *args, **kwargs)
        descriptor = re.search(r'tma_gbasis = <"([^:]+):', str(atom.type))
        assert descriptor is not None
        shape = ast.literal_eval(descriptor[1])
        rows.append(
            (
                len(shape) if isinstance(shape, tuple) else 1,
                cute.rank(result[1].iterator),
            )
        )
        return result

    monkeypatch.setattr(cpasync, "tma_partition", observed)
    runtime = Sm100BlockScaledGemm(m, n, 64, 128, 64, 2, 1, True, 152)
    ws = cute.runtime.make_fake_tensor(
        cutlass.Uint8, (runtime.workspace_bytes,), (1,), assumed_align=16
    )
    out = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (m, n), (n, 1), assumed_align=16
    )
    initial = torch.cuda.is_initialized()
    cute.compile(
        runtime,
        ws,
        out,
        cutlass.Float32(1),
        driver.CUstream(0),
        no_jit_engine=True,
        no_cache=True,
    )
    assert len(rows) == 4 and all(a == b for a, b in rows)
    assert torch.cuda.is_initialized() is initial
