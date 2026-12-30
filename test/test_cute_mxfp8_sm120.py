"""SM120 native MXFP8 ``hl.dot_scaled`` (``mxfp8_sm120``): the warp-level block-scaled MMA plan.

CPU tests bind for a modelled RTX 5090 (capability 12.0, 170 SMs, 99 KiB SMEM) and check which forms the
native plan proves (and so take it by default), the whole-root wrapper plan and its rendered host entry, and
compile the plans the GPU tests run, and the runtime's hand-rendered epilogue and schedule extension points, for
sm_120a without a device.  The ``cuda`` tests run the default config on SM120 hardware against the dequantized
float64 product, and the runtime's epilogue and schedule extension points through a hand-rendered host entry.
"""

from __future__ import annotations

import functools
from typing import cast

from cuda.bindings.driver import CUstream
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
import pytest
import torch

import helion
from helion._compiler.cute.block_scaled_config import SM120_EPI_TILE
from helion._compiler.cute.block_scaled_config import SM120_TILE
from helion._compiler.cute.block_scaled_config import block_scaled_workspace_shape
from helion._compiler.cute.mxfp8_prepare import exec_entry
from helion._compiler.cute.mxfp8_prepare import scale_preparation_source
from helion._compiler.cute.sm120_block_scaled_entry import build_entry
from helion._compiler.cute.sm120_block_scaled_entry import gemm_call
from helion._compiler.cute.sm120_block_scaled_entry import mxfp8_entry_source
from helion._compiler.cute.sm120_block_scaled_entry import operand_view
from helion._compiler.cute.sm120_block_scaled_entry import scale_factor_views
from helion._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from helion._compiler.cute.sm120_block_scaled_runtime import Sm120AlphaEpilogue
from helion._compiler.cute.sm120_block_scaled_runtime import Sm120BlockScaledGemmKernel
from helion._compiler.cute.sm120_block_scaled_runtime import Sm120Epilogue
from helion._compiler.cute.sm120_block_scaled_runtime import Sm120Schedule
from helion._compiler.cute.sm120_block_scaled_runtime import Sm120VectorScaleEpilogue
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_entry_sm120_offline
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import SM120_NUM_SM
from helion._testing.cute_sm120 import not_sm100
from helion._testing.cute_sm120 import not_sm120
from helion._testing.cute_sm120 import run_preparation
from helion._testing.cute_sm120 import sm120_plan
from helion._testing.cute_sm120 import sm120_render_target
from helion.autotuner.config_generation import ConfigGeneration
from helion.experimental.sm120_prepared import blocked_scales
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = a.shape
    n = b.shape[0]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        result = hl.dot_scaled(
            a[row, :], sa[row, :], "e4m3", b[col, :].T, sb[col, :], "e4m3", acc=acc
        )
        out[row, col] = result.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_kn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, _ = a.shape
    n = b.shape[1]
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        result = hl.dot_scaled(
            a[row, :], sa[row, :], "e4m3", b[:, col], sb[col, :], "e4m3", acc=acc
        )
        out[row, col] = result.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_packed(
    a: torch.Tensor,
    b: torch.Tensor,
    sa_words: torch.Tensor,
    sb_words: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[0]
    for row, col in hl.tile([m, n]):
        groups = hl.arange(k // 32)
        shift = ((groups % 4) * 8)[None, :]
        sa = ((hl.load(sa_words, [row, groups // 4]) >> shift) & 255).to(torch.uint8)
        sb = ((hl.load(sb_words, [col, groups // 4]) >> shift) & 255).to(torch.uint8)
        out[row, col] = hl.dot_scaled(
            a[row, :], sa, "e4m3", b[col, :].T, sb, "e4m3"
        ).to(out.dtype)
    return out


_KERNELS = {"nt": _mxfp8_nt, "kn": _mxfp8_kn, "packed": _mxfp8_packed}


def _scale_words(scale: torch.Tensor) -> torch.Tensor:
    """Per-32 scale bytes [rows, K/32] as MN-major packed int32 words [rows, K/128]."""
    rows, groups = scale.shape
    words = torch.empty_strided(
        (rows, groups // 4),
        (1, (rows + 3) // 4 * 4),
        dtype=torch.int32,
        device=scale.device,
    )
    return words.copy_(scale.view(torch.int32))


def _inputs(
    form: str,
    m: int,
    n: int,
    k: int,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out_columns: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, ...]:
    """(a, b, scale a, scale b, out): ``b`` is [N, K] or, for ``kn``, the K-contiguous [K, N] view."""
    if device == "cpu":
        a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
        b = torch.empty((n, k), dtype=torch.float8_e4m3fn)
        sa = torch.empty((m, k // 32), dtype=torch.uint8)
        sb = torch.empty((n, k // 32), dtype=torch.uint8)
    else:
        a = (torch.randn(m, k, device=device) * 2).to(torch.float8_e4m3fn)
        b = (torch.randn(n, k, device=device) * 2).to(torch.float8_e4m3fn)
        sa = torch.randint(120, 129, (m, k // 32), device=device, dtype=torch.uint8)
        sb = torch.randint(120, 129, (n, k // 32), device=device, dtype=torch.uint8)
    out = torch.empty((m, out_columns or n), dtype=out_dtype, device=device)[:, :n]
    if form == "packed":
        return a, b, _scale_words(sa), _scale_words(sb), out
    return a, b.T if form == "kn" else b, sa, sb, out


@onlyBackends(["cute"])
class TestSm120Mxfp8Plan(TestCase):
    def _default(self, form: str, *shape: int, **kwargs: object) -> tuple[object, str]:
        with sm120_render_target():
            bound = _KERNELS[form]._bind_isolated(_inputs(form, *shape, **kwargs))
            config = bound.config_spec.default_config()
            return bound, bound.to_code(config)

    def test_default_config_takes_the_native_plan(self) -> None:
        # The generic CuTe dot_scaled lowering refuses the full-K ``b[col, :].T`` form; the native plan proves it,
        # the K-contiguous ``b[:, col]`` view and packed int32 scale words.
        for form, shape, address in (
            ("nt", (73, 136, 160), "row * 5 + group * 1"),
            ("kn", (256, 384, 512), "row * 16 + group * 1"),
            ("packed", (257, 264, 512), "row * 4 + (group // 4) * 1040 + group % 4"),
        ):
            with self.subTest(form=form):
                bound, source = self._default(form, *shape)
                self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, True)
                (plan,) = [p for p in wrapper_plans(source) if p["kind"] == SM120_KIND]
                m, n, k = shape
                mp, np_, kp = block_scaled_workspace_shape(m, n, k, 128, 128)
                self.assertEqual(
                    (plan["format"], plan["m"], plan["n"], plan["k"], plan["num_sm"]),
                    ("mxfp8", m, n, k, 170),
                )
                self.assertEqual(plan["workspace_bytes"], (mp + np_) * kp // 32)
                self.assertEqual(plan["rhs_transposed"], form == "kn")
                self.assertEqual(plan["lhs_scale_address"], address)
                self.assertEqual(plan["scale_value"], 1.0)
                self.assertEqual(
                    plan["operands"],
                    ("lhs", "rhs", "lhs_scale", "rhs_scale", "workspace", "out"),
                )
                # The host entry: byte scale preparation, then the GEMM over the operands in place.
                entry = mxfp8_entry_source(plan)
                compile(entry, "<entry>", "exec")
                self.assertIn("def _prepare(sa: cute.Tensor, sb: cute.Tensor", entry)
                self.assertIn(
                    "_gemm(a3, b3, sfa, sfb, c3, (alpha,), 170, stream)", entry
                )
                self.assertIn(
                    f"stride=({'b.stride[1]' if form == 'kn' else 'b.stride[0]'}, 1,",
                    entry,
                )

    def test_unproved_forms_keep_the_generic_default(self) -> None:
        # Forms the native plan declines are not native by default: an output row TMA cannot store (129 bf16
        # columns), an fp32 output and unit M / N extents.  ``b[:, col]`` still lowers on the generic path.
        bound, source = self._default("kn", 73, 129, 160)
        self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, False)
        self.assertNotIn(SM120_KIND, source)
        for shape, kwargs in (
            ((128, 128, 128), {"out_dtype": torch.float32}),
            ((1, 128, 64), {}),
            ((73, 1, 160), {"out_columns": 8}),
        ):
            with self.subTest(shape=shape), sm120_render_target():
                bound = _mxfp8_nt._bind_isolated(_inputs("nt", *shape, **kwargs))
                self.assertIs(bound.config_spec.cute_mxfp8_mma_available, True)
                self.assertIs(
                    bound.config_spec.cute_sm120_block_scaled_available, False
                )
                self.assertIsNot(
                    bound.config_spec.default_config().config.get("cute_scaled_mma"),
                    True,
                )

    def test_explicit_native_plan_needs_the_proof(self) -> None:
        with sm120_render_target():
            bound = _mxfp8_nt._bind_isolated(_inputs("nt", 73, 129, 160))
            config = bound.config_spec.default_config().config
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "cute_scaled_mma"):
                bound.to_code(
                    helion.Config.from_dict(config | {"cute_scaled_mma": True})
                )

    def test_configs_omitting_the_knob_take_the_native_plan(self) -> None:
        # ``cute_scaled_mma`` is an implicit-default key: normalization drops it from a config that omits it, so
        # the planner and the native root's knob collapse fall back to the proved SM120 default.
        for form in ("nt", "kn"):
            with self.subTest(form=form), sm120_render_target():
                bound = _KERNELS[form]._bind_isolated(_inputs(form, 256, 384, 512))
                narrow, wide = (
                    helion.Config(block_sizes=sizes) for sizes in ([32, 32], [16, 64])
                )
                normalized = bound.config_spec.normalized_config(narrow)
                self.assertNotIn("cute_scaled_mma", normalized.config)
                self.assertEqual(bound.config_spec.normalized_config(wide), normalized)
                self.assertIn(SM120_KIND, bound.to_code(narrow))

    def test_persistent_pid_keeps_the_generic_lowering(self) -> None:
        # The SM120 planners need a flat launch: under a persistent pid_type the omitted knob defaults to False
        # (``b[:, col]`` keeps its generic lowering, as before this plan existed) and an explicit True is invalid.
        with sm120_render_target():
            bound = _mxfp8_kn._bind_isolated(_inputs("kn", 256, 384, 512))
            self.assertIn("persistent_blocked", bound.config_spec.allowed_pid_types)
            config = helion.Config(block_sizes=[32, 32], pid_type="persistent_blocked")
            self.assertNotIn(SM120_KIND, bound.to_code(config))
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "flat pid_type"):
                bound.to_code(
                    helion.Config.from_dict(config.config | {"cute_scaled_mma": True})
                )

    def test_without_the_knob_the_generic_path_refuses_full_k(self) -> None:
        # Why ``b[col, :].T`` is native-only (``mxfp8_sm120.generic_lowering_refuses``): with the native plan turned
        # off (the knob opened up by hand), the generic lowering refuses the contraction.
        with sm120_render_target():
            bound = _mxfp8_nt._bind_isolated(_inputs("nt", 256, 384, 512))
            config = bound.config_spec.default_config().config
            self.assertEqual(
                {key for key in config if key.startswith("cute_scaled")},
                {"cute_scaled_mma"},
            )
            bound.config_spec.cute_sm120_block_scaled_native_only = False
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "full K slices"):
                bound.to_code(
                    helion.Config.from_dict(config | {"cute_scaled_mma": False})
                )

    def test_native_only_kernels_never_search_the_generic_lowering(self) -> None:
        # ``b[col, :].T`` and packed int32 scale words have no generic lowering on SM120 under any config: the knob
        # offers the native plan alone, every config of the random population renders it, and an explicit False is
        # invalid, as is an explicit persistent pid_type (the native plans need a flat launch), which repairs (the
        # autotuner's, for a seed) turn flat.  ``b[:, col]`` with byte scales keeps both values (the generic lowering
        # compiles some configs).
        for form, native_only in (("nt", True), ("packed", True), ("kn", False)):
            with self.subTest(form=form), sm120_render_target():
                bound = _KERNELS[form]._bind_isolated(_inputs(form, 256, 384, 512))
                spec = bound.config_spec
                self.assertIs(spec.cute_sm120_block_scaled_native_only, native_only)
                self.assertEqual(
                    spec._flat_fields()["cute_scaled_mma"].choices,
                    (True,) if native_only else (True, False),
                )
                # An explicit cute_scaled_mma outside its choices (1 for every form; False where native-only) is
                # repaired before the replaced root's knobs collapse too: one normalization settles the config.
                for value in (1, False) if native_only else (1,):
                    seed = helion.Config(block_sizes=[16, 64], cute_scaled_mma=value)
                    spec.normalize(seed, _fix_invalid=True)
                    self.assertIs(seed.config.get("cute_scaled_mma", True), True)
                    self.assertEqual(
                        seed.config["block_sizes"],
                        spec.default_config().config["block_sizes"],
                    )
                    again = helion.Config.from_dict(dict(seed.config))
                    spec.normalize(again)
                    self.assertEqual(again, seed)
                if not native_only:
                    continue
                for config in ConfigGeneration(spec).random_population(12):
                    self.assertIsNot(config.config.get("cute_scaled_mma"), False)
                    self.assertIn(SM120_KIND, bound.to_code(config))
                default = spec.default_config().config
                with self.assertRaisesRegex(
                    helion.exc.InvalidConfig, "no generic CuTe lowering"
                ):
                    bound.to_code(
                        helion.Config.from_dict(default | {"cute_scaled_mma": False})
                    )
                for pid_type in ("persistent_blocked", "persistent_interleaved"):
                    self.assertIn(pid_type, spec.allowed_pid_types)
                    persistent = helion.Config.from_dict(
                        default | {"pid_type": pid_type}
                    )
                    with self.assertRaisesRegex(
                        helion.exc.InvalidConfig, "needs pid_type='flat'"
                    ):
                        bound.to_code(persistent)
                    spec.normalize(persistent, _fix_invalid=True)
                    self.assertEqual(persistent.config.get("pid_type", "flat"), "flat")
                    self.assertIn(SM120_KIND, bound.to_code(persistent))
                    # The repair comes before the replaced root's knobs collapse: the seed's own tile collapses to the
                    # default in the same normalization (as for the seed spelled flat), and a second changes nothing.
                    seed = helion.Config(block_sizes=[16, 64], pid_type=pid_type)
                    spec.normalize(seed, _fix_invalid=True)
                    self.assertEqual(
                        seed.config["block_sizes"],
                        spec.default_config().config["block_sizes"],
                    )
                    flat = helion.Config(block_sizes=[16, 64], pid_type="flat")
                    spec.normalize(flat)
                    self.assertEqual(seed, flat)
                    again = helion.Config.from_dict(dict(seed.config))
                    spec.normalize(again)
                    self.assertEqual(again, seed)

    def test_sm100_still_gets_the_tcgen05_plan(self) -> None:
        with cpu_render_target(capability=(10, 0), num_sm=148, is_hip=False):
            bound = _mxfp8_nt._bind_isolated(_inputs("nt", 256, 384, 512))
            self.assertIs(bound.config_spec.cute_sm120_block_scaled_available, False)
            config = bound.config_spec.default_config().config | {
                "cute_scaled_mma": True,
                "cute_collective_mma": False,
                "cute_scaled_tile_n": 128,
                "cute_scaled_tile_k": 128,
                "cute_scaled_stages": 3,
                "cute_scaled_cluster_m": 1,
            }
            source = bound.to_code(helion.Config.from_dict(config))
        kinds = [p["kind"] for p in wrapper_plans(source)]
        self.assertIn("block_scaled_mma", kinds)
        self.assertNotIn(SM120_KIND, kinds)


# The GPU tests' plan forms (form, M, N, K, output dtype): byte scales with both B layouts, partial tiles in every
# dimension, a decode-like single partial tile and packed int32 scale words.
_GPU_FORMS = {
    "nt_bf16": ("nt", 256, 384, 512, torch.bfloat16),
    "nt_fp16_partial_tiles": ("nt", 300, 208, 160, torch.float16),
    "kn_bf16_single_tile": ("kn", 128, 136, 256, torch.bfloat16),
    "nt_bf16_decode_like_single_tile": ("nt", 16, 96, 64, torch.bfloat16),
    "packed_scale_words": ("packed", 257, 264, 512, torch.bfloat16),
}


@pytest.mark.parametrize("form", _GPU_FORMS.values(), ids=_GPU_FORMS.keys())
def test_plan_compiles_for_sm120a(form: tuple[object, ...]) -> None:
    # Each form the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the byte
    # scale preparation and the block-scaled GEMM (ptxas fails a GEMM whose stage ring overflows the 99 KiB of SMEM).
    name, m, n, k, out_dtype = form
    assert isinstance(name, str)
    module = compile_sm120_offline(
        _KERNELS[name],
        _inputs(name, m, n, k, out_dtype=out_dtype),
    )
    assert SM120_KIND in module.source
    assert ".target sm_120a" in module.ptx
    assert {
        mma.split(".")[3] for mma in module.instructions("mma.sync.aligned.kind")
    } == {"kind::mxf8f6f4"}


class _Fold2(Sm120AlphaEpilogue):
    """``fold = 2``: output column block ``e`` combines accumulator blocks ``2e`` and ``2e + 1``."""

    fold = 2

    def combine(self, fragments, args, c_dtype):
        return (fragments[0] * args[0] + fragments[1]).to(c_dtype)


# The runtime's epilogue modes and schedule through a hand-rendered host entry, (epilogue, schedule, fold,
# epilogue args) by name: the vector-scale mode per row (the NVFP4 plan's activation scale, under a non-default tile
# schedule) and per column (``axis=1``, the base of the W4A8 column-scale mode), and ``fold = 2``.
_RUNTIME_MODES: dict[str, tuple[Sm120Epilogue, Sm120Schedule | None, int, str]] = {
    "row scale": (
        Sm120VectorScaleEpilogue(),
        Sm120Schedule(swizzle_size=2, raster_along_m=False),
        1,
        "(vec, pts)",
    ),
    "column scale": (Sm120VectorScaleEpilogue(axis=1), None, 1, "(cvec, pts)"),
    "fold 2": (_Fold2(), None, 2, "(alpha,)"),
}
_RUNTIME_SHAPE = (300, 512, 256)
# The entry's pointer arguments and their element types.
_RUNTIME_POINTERS = {
    "pa": cutlass.Float8E4M3FN,
    "pb": cutlass.Float8E4M3FN,
    "psa": cutlass.Uint8,
    "psb": cutlass.Uint8,
    "pw": cutlass.Uint8,
    "pc": cutlass.BFloat16,
    "pv": cutlass.Float32,
    "pcv": cutlass.Float32,
    "pp": cutlass.Float32,
}


def _runtime_workspace_bytes() -> int:
    m, n, k = _RUNTIME_SHAPE
    mp, np_, kp = block_scaled_workspace_shape(m, n, k, 128, 128)
    return (mp + np_) * kp // 32


def _runtime_entry(mode: str, num_sm: int) -> object:
    """The host entry of the MXFP8 GEMM of ``_RUNTIME_SHAPE`` under ``_RUNTIME_MODES[mode]`` on ``num_sm`` SMs:
    ``_entry(<_RUNTIME_POINTERS>, alpha, stream)``, its output ``N // fold`` columns wide."""
    epilogue, schedule, fold, epilogue_args = _RUNTIME_MODES[mode]
    m, n, k = _RUNTIME_SHAPE
    columns = n // fold
    address = f"row * {k // 32} + group * 1"
    prepare, threads = scale_preparation_source(m, n, k, 128, 128, address, address)
    mp, np_, kp = block_scaled_workspace_shape(m, n, k, 128, 128)
    pointers = ", ".join(f"{name}: cute.Pointer" for name in _RUNTIME_POINTERS)
    source = prepare + "\n".join(
        [
            "",
            "",
            "@cute.jit",
            f"def _entry({pointers}, alpha: cutlass.Float32, stream: CUstream):",
            *(
                f"    {name} = cute.make_tensor({pointer}, cute.make_layout({layout}))"
                for name, pointer, layout in (
                    ("sa", "psa", f"({m}, {k // 32}), stride=({k // 32}, 1)"),
                    ("sb", "psb", f"({n}, {k // 32}), stride=({k // 32}, 1)"),
                    ("workspace", "pw", f"{_runtime_workspace_bytes()}"),
                    ("vec", "pv", f"{m}"),
                    ("cvec", "pcv", f"{n}"),
                    ("pts", "pp", "1"),
                )
            ),
            f"    _prepare(sa, sb, workspace).launch(grid=({(threads + 255) // 256}, 1, 1), block=(256, 1, 1), stream=stream)",
            operand_view("a3", "pa", m, k, f"{k}"),
            operand_view("b3", "pb", n, k, f"{k}"),
            operand_view("c3", "pc", m, columns, f"{columns}"),
            *scale_factor_views("cutlass.Float8E8M0FNU", mp * kp // 32, np_ * kp // 32),
            gemm_call({"num_sm": num_sm}, epilogue_args),
            "",
        ]
    )
    return build_entry(
        {"format": "mxfp8", "num_sm": num_sm, "swizzle": 1},
        source,
        sf_vec_size=32,
        epilogue=epilogue,
        schedule=schedule,
    )


def _fake_pointers(*dtypes: type[cutlass.Numeric]) -> list[object]:
    """Global-memory pointers of ``dtypes`` for an offline compile, which reads no address."""
    return [
        make_ptr(dtype, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
        for dtype in dtypes
    ]


@pytest.mark.parametrize("mode", _RUNTIME_MODES)
def test_runtime_epilogue_modes_compile_for_sm120a(mode: str) -> None:
    # The hand-rendered entries of ``test_runtime_epilogue_modes_and_schedule`` (extension points of the runtime no
    # plan uses as they stand) compiled offline for sm_120a.
    module = compile_entry_sm120_offline(
        _runtime_entry(mode, SM120_NUM_SM),
        *_fake_pointers(*_RUNTIME_POINTERS.values()),
        cutlass.Float32(1.0),
        CUstream(0),
    )
    assert ".target sm_120a" in module.ptx
    assert any(
        "kind::mxf8f6f4.block_scale" in mma for mma in module.instructions("mma.sync")
    )


def test_retrace_keeps_the_cta_size() -> None:
    # A host entry's GEMM object traces again when the entry is compiled again (a re-specialization): its CTA stays
    # three warpgroups (one DMA warp padded to a warpgroup, two math warpgroups).
    gemm = Sm120BlockScaledGemmKernel(
        cutlass.Float32,
        32,
        SM120_TILE,
        SM120_EPI_TILE,
        epilogue=Sm120AlphaEpilogue(),
        schedule=Sm120Schedule(),
    )
    source = "\n".join(
        [
            "@cute.jit",
            "def _entry(pa: cute.Pointer, pw: cute.Pointer, pc: cute.Pointer, alpha: cutlass.Float32, stream: CUstream):",
            "    workspace = cute.make_tensor(pw, cute.make_layout(1024))",
            operand_view("a3", "pa", 128, 128, "128"),
            operand_view("b3", "pa", 128, 128, "128"),
            operand_view("c3", "pc", 128, 128, "128"),
            *scale_factor_views("cutlass.Float8E8M0FNU", 512, 512),
            gemm_call({"num_sm": 1}, "(alpha,)"),
            "",
        ]
    )
    entry = exec_entry(
        source,
        "test_sm120_retrace",
        {"cutlass": cutlass, "cute": cute, "CUstream": CUstream, "_gemm": gemm},
    )
    arguments = (
        *_fake_pointers(cutlass.Float8E4M3FN, cutlass.Uint8, cutlass.BFloat16),
        cutlass.Float32(1.0),
        CUstream(0),
    )
    for _ in range(2):
        compile_entry_sm120_offline(entry, *arguments)
        assert gemm.threads_per_cta == 384


def _dequantize(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.double() * torch.exp2(scale.double() - 127).repeat_interleave(32, 1)


def _scale_bytes(form: str, scale: torch.Tensor) -> torch.Tensor:
    """The [rows, K / 32] scale bytes of a form's scale argument (packed int32 words unpacked)."""
    return scale.contiguous().view(torch.uint8) if form == "packed" else scale


def _assert_exact_product(form: str, args: tuple[torch.Tensor, ...]) -> None:
    """``out`` (the last of ``_inputs``' arguments) is the dequantized float64 product, rounded once to its dtype."""
    a, b, sa, sb, out = args
    b_nk = b.T if form == "kn" else b
    expected = _dequantize(a, _scale_bytes(form, sa)) @ (
        _dequantize(b_nk, _scale_bytes(form, sb)).T
    )
    # The fp32 products are exact and the fp32 sum's error stays far below an output ulp: the result is the
    # exact product rounded once to the output dtype.
    torch.testing.assert_close(
        out.double(),
        expected,
        rtol={torch.bfloat16: 2**-7, torch.float16: 2**-10}[out.dtype],
        atol=2**-14 * expected.abs().max().item(),
    )


@pytest.mark.sm120
@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm120, "needs SM120 hardware")
class TestSm120Mxfp8Gpu(RefEagerTestDisabled, TestCase):
    def _check(self, form: str, m: int, n: int, k: int, out_dtype: torch.dtype) -> None:
        torch.manual_seed(0)
        args = _inputs(form, m, n, k, out_dtype=out_dtype, device=DEVICE)
        args[-1].fill_(float("nan"))
        bound = _KERNELS[form].bind(args)
        config = bound.config_spec.default_config()
        self.assertIs(config.config.get("cute_scaled_mma"), True)
        self.assertIn(SM120_KIND, bound.to_code(config))
        bound.compile_config(config)(*args)
        _assert_exact_product(form, args)

    def test_nt_bf16(self) -> None:
        self._check("nt", 256, 384, 512, torch.bfloat16)

    def test_nt_fp16_partial_tiles(self) -> None:
        # K % 128 != 0 (a partial K tile), M and N not multiples of the 128x128 CTA tile.
        self._check("nt", 300, 208, 160, torch.float16)

    def test_kn_bf16_single_tile(self) -> None:
        self._check("kn", 128, 136, 256, torch.bfloat16)

    def test_nt_bf16_decode_like_single_tile(self) -> None:
        # One partial CTA tile in every dimension: a decode-like M of 16, N = 96 and K = 64 (half a K tile).
        self._check("nt", 16, 96, 64, torch.bfloat16)

    def test_packed_scale_words(self) -> None:
        self._check("packed", 257, 264, 512, torch.bfloat16)

    def test_negative_views_are_refused(self) -> None:
        # The host entry takes every tensor by data pointer, and the binding key does not tell a lazily negated view
        # from its storage: the launcher refuses one on every launch, after a plain call of the same binding too.
        torch.manual_seed(0)
        args = _inputs("nt", 256, 384, 512, device=DEVICE)
        bound = _mxfp8_nt.bind(args)
        compiled = bound.compile_config(bound.config_spec.default_config())
        compiled(*args)
        a, b, sa, sb, out = args
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
            compiled(a, b, sa, sb, torch._neg_view(out))

    def test_scale_byte_255_is_nan(self) -> None:
        # E8M0 byte 255 is NaN (``hl.dot_scaled`` documents it for E8M0 scales in every storage; the MMA reads
        # UE8M0): the native plan and reference mode give NaN exactly in the row and the column that read it, and
        # the reference product elsewhere.  The operands are positive, so no +inf and -inf products cancel to NaN:
        # the NaN comes from the scale decode alone (a byte read as 2 ** 128 would give +inf there).
        torch.manual_seed(0)
        a, b, sa, sb, out = _inputs("nt", 256, 256, 256, device=DEVICE)
        a.view(torch.uint8).bitwise_and_(0x7F)
        b.view(torch.uint8).bitwise_and_(0x7F)
        sa[3, 1] = 255
        sb[5, 6] = 255
        bound = _mxfp8_nt.bind((a, b, sa, sb, out))
        config = bound.config_spec.default_config()
        self.assertIn(SM120_KIND, bound.to_code(config))
        bound.compile_config(config)(a, b, sa, sb, out)
        reference = helion.kernel(
            _mxfp8_nt.fn,
            backend="cute",
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )(a, b, sa, sb, torch.empty_like(out))
        nan = torch.zeros(out.shape, dtype=torch.bool, device=DEVICE)
        nan[3, :] = True
        nan[:, 5] = True
        self.assertTrue(torch.equal(out.isnan(), nan))
        self.assertTrue(torch.equal(reference.isnan(), nan))
        finite_a, finite_b = sa.clone(), sb.clone()
        finite_a[3, 1] = finite_b[5, 6] = 127
        expected = _dequantize(a, finite_a) @ _dequantize(b, finite_b).T
        torch.testing.assert_close(
            out.double()[~nan],
            expected[~nan],
            rtol=2**-7,
            atol=2**-14 * expected.abs().max().item(),
        )

    def test_runtime_epilogue_modes_and_schedule(self) -> None:
        # The runtime's epilogue modes and schedule through a hand-rendered host entry (``_RUNTIME_MODES``): the
        # vector-scale mode per row and per column, and ``fold = 2`` (output column block ``e`` combines accumulator
        # blocks ``2e`` and ``2e + 1``).
        m, n, k = _RUNTIME_SHAPE
        torch.manual_seed(0)
        a, b, sa, sb, _ = _inputs("nt", m, n, k, device=DEVICE)
        row_scale = torch.rand(m, device=DEVICE) + 0.5
        column_scale = torch.rand(n, device=DEVICE) + 0.5
        pts = torch.tensor([0.75], device=DEVICE)
        num_sm = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        workspace = torch.empty(
            (_runtime_workspace_bytes(),), dtype=torch.uint8, device=DEVICE
        )
        accumulators = _dequantize(a, sa) @ _dequantize(b, sb).T
        blocks = accumulators.view(m, n // 64, 2, 32)
        for mode, alpha, expected in (
            ("row scale", 1.0, accumulators * row_scale.double()[:, None] * 0.75),
            (
                "column scale",
                1.0,
                accumulators * column_scale.double()[None, :] * 0.75,
            ),
            (
                "fold 2",
                2.0,
                (2.0 * blocks[:, :, 0] + blocks[:, :, 1]).reshape(m, n // 2),
            ),
        ):
            with self.subTest(mode):
                entry = _runtime_entry(mode, num_sm)
                columns = n // _RUNTIME_MODES[mode][2]
                out = torch.full(
                    (m, columns), float("nan"), dtype=torch.bfloat16, device=DEVICE
                )
                tensors = (a, b, sa, sb, workspace, out, row_scale, column_scale, pts)
                entry(
                    *(
                        make_ptr(
                            dtype,
                            t.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        for t, dtype in zip(
                            tensors, _RUNTIME_POINTERS.values(), strict=True
                        )
                    ),
                    cutlass.Float32(alpha),
                    CUstream(torch.cuda.current_stream().cuda_stream),
                )
                torch.testing.assert_close(
                    out.double(),
                    expected,
                    rtol=2**-7,
                    atol=2**-14 * expected.abs().max().item(),
                )


@functools.cache
def _triton(form: str) -> helion.Kernel:
    """The form's source on the Triton backend, once per module."""
    return helion.kernel(
        _KERNELS[form].fn, backend="triton", static_shapes=True, autotune_effort="none"
    )


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfFn(not_sm100, "needs SM100 hardware")
class TestSm120Mxfp8SourceSm100(RefEagerTestDisabled, TestCase):
    def test_sources_match_the_reference(self) -> None:
        # The sources the native plan replaces, compiled by the Triton backend (``tl.dot_scaled`` on SM100's native
        # block-scaled MMA), against the reference the SM120 GPU tests compare the plan with: the forms those tests
        # run, with a power-of-two K (a full-K Triton tile does not pad).
        for form, m, n, k, out_dtype in (
            ("nt", 256, 384, 512, torch.bfloat16),
            ("nt", 300, 208, 256, torch.float16),
            ("kn", 128, 136, 256, torch.bfloat16),
            ("nt", 16, 96, 64, torch.bfloat16),
            ("packed", 257, 264, 512, torch.bfloat16),
        ):
            with self.subTest(form=form, shape=(m, n, k), out_dtype=out_dtype):
                torch.manual_seed(0)
                args = _inputs(form, m, n, k, out_dtype=out_dtype, device=DEVICE)
                args[-1].fill_(float("nan"))
                _triton(form)(*args)
                _assert_exact_product(form, args)


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestSm120Mxfp8PreparationGpu(RefEagerTestDisabled, TestCase):
    def test_preparation_lays_the_scales_out_as_blocked_scales(self) -> None:
        # The plan's byte scale preparation (its host entry without the GEMM: no SM120 instruction, so any CUDA GPU)
        # writes every workspace byte, the activation's then the weight's scales in the layout of
        # ``helion.experimental.sm120_prepared.blocked_scales``, bytes 0 and 255 (2 ** -127 and NaN) as they are:
        # byte scales with partial tiles and packed int32 scale words.
        for form, shape in (("nt", (300, 208, 160)), ("packed", (257, 264, 512))):
            with self.subTest(form=form):
                torch.manual_seed(0)
                plan = sm120_plan(_KERNELS[form], _inputs(form, *shape))
                a, b, sa, sb, out = _inputs(form, *shape, device=DEVICE)
                m, n, k = shape
                byte_scales = [
                    torch.randint(
                        0, 256, (rows, k // 32), dtype=torch.uint8, device=DEVICE
                    )
                    for rows in (m, n)
                ]
                if form == "packed":
                    sa, sb = (_scale_words(scale) for scale in byte_scales)
                else:
                    sa, sb = byte_scales
                workspace = torch.full(
                    (cast("int", plan["workspace_bytes"]),),
                    0xEE,
                    dtype=torch.uint8,
                    device=DEVICE,
                )
                run_preparation(plan, (a, b, sa, sb, workspace, out))
                expected = torch.cat([blocked_scales(scale) for scale in byte_scales])
                self.assertTrue(torch.equal(workspace, expected))


@onlyBackends(["cute"])
class TestSm120Mxfp8Reference(TestCase):
    def test_scale_byte_255_is_nan(self) -> None:
        # The reference-mode half of ``TestSm120Mxfp8Gpu.test_scale_byte_255_is_nan``, on CPU: E8M0 byte 255 is NaN
        # (``hl.dot_scaled`` documents it for E8M0 scales in every storage) exactly in the row and the column that
        # read it, and the dequantized product elsewhere.  The operands are positive, so no +inf and -inf products
        # cancel to NaN: the NaN comes from the scale decode alone.
        torch.manual_seed(0)
        a, b = (
            (torch.rand(256, 256) * 4 + 0.25).to(torch.float8_e4m3fn) for _ in range(2)
        )
        sa, sb = (
            torch.randint(120, 129, (256, 8), dtype=torch.uint8) for _ in range(2)
        )
        sa[3, 1] = 255
        sb[5, 6] = 255
        out = helion.kernel(
            _mxfp8_nt.fn,
            backend="cute",
            static_shapes=True,
            ref_mode=helion.RefMode.EAGER,
        )(a, b, sa, sb, torch.empty(256, 256, dtype=torch.bfloat16))
        nan = torch.zeros(out.shape, dtype=torch.bool)
        nan[3, :] = True
        nan[:, 5] = True
        self.assertTrue(torch.equal(out.isnan(), nan))
        finite_a, finite_b = sa.clone(), sb.clone()
        finite_a[3, 1] = finite_b[5, 6] = 127
        expected = _dequantize(a, finite_a) @ _dequantize(b, finite_b).T
        torch.testing.assert_close(
            out.double()[~nan],
            expected[~nan],
            rtol=2**-7,
            atol=2**-14 * expected.abs().max().item(),
        )
