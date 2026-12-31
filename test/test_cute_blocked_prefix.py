"""Generated CTA shapes, prefix ownership and scalar fallbacks for int32 scans."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("cutlass")

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.blocked_scan import add_blocked_scan_seeds
from helion._compiler.cute.target_facts import GB300
from helion._testing import import_path
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_scan_kernels import changed_layout_scan_case
from helion._testing.cute_scan_kernels import pitched_scan
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.aot_structural_export import _export_call_key
from helion.autotuner.aot_structural_export import export_runtime_guards
from helion.autotuner.aot_structural_policy import attach_model_policy
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.runtime.cute.launcher import _validate_compiled_dtypes
from helion.runtime.cute.structural_policy import CuteStructuralPolicy

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("generated CuTe source needs compiled mode"),
    pytest.mark.cpu_render(GB300, fake_device_sm_count=152),
]


@helion.kernel(backend="cute", static_shapes=True)
def _flat(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    out = torch.empty_like(flat)
    for _ in hl.grid(1):
        values = flat[:]
        out[:] = hl.cumsum(values, 0, dtype=torch.int32) - values
    return out.view_as(x)


@helion.kernel(backend="cute", static_shapes=True)
def _rows(x: torch.Tensor, reverse: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for r in hl.grid(x.size(0)):
        values = x[r, :]
        out[r, :] = hl.cumsum(values, 0, reverse=reverse, dtype=x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _into(x: torch.Tensor, out: torch.Tensor) -> None:
    for _ in hl.grid(1):
        out[:] = hl.cumsum(x[:], 0, dtype=torch.int32)


@helion.kernel(backend="cute", static_shapes=True)
def _absolute_view(x: torch.Tensor) -> torch.Tensor:
    view = x.as_strided(x.shape, (1,), storage_offset=0)
    out = torch.empty_like(view)
    for _ in hl.grid(1):
        out[:] = hl.cumsum(view[:], 0, dtype=torch.int32)
    return out


def _config(threads: int) -> helion.Config:
    return helion.Config(
        num_threads=[threads],
        cute_vector_widths=[4, 1],
        cute_lane_layouts=["blocked", "blocked"],
        pid_type="flat",
    )


@pytest.mark.usefixtures("seeds_by_structure")
def test_additive_prefix_seeds_render_their_requested_geometry() -> None:
    bound = cpu_bind(_flat, (torch.empty((4, 352), dtype=torch.int32),))
    seeds = [
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.num_threads in ([128], [256])
    ]
    assert {s.num_threads[0] for s in seeds} == {128, 256}
    # Seeds are also made outside the binding's environment.
    host = bound.host_function
    assert host is not None and not CompileEnvironment.has_current()
    made = add_blocked_scan_seeds(bound.env, host.device_ir, [])
    assert [s.num_threads for s in made] == [[128], [256]]
    for seed in seeds:
        threads = seed.num_threads[0]
        code = bound.to_code(seed)
        assert f"1408, {threads}, 4, True)" in code
        assert f"block=({threads}, 1, 1)" in code
    assert "_helion_blocked_prefix" not in bound.to_code(_config(32))


def test_row_pitch_controls_packetization() -> None:
    for width, packet in ((1536, 4), (513, 1)):
        bound = cpu_bind(_rows, (torch.empty((3, width), dtype=torch.int32), False))
        code = bound.to_code(_config(128))
        assert f"{width}, 128, {packet}, False)" in code
        assert "_launcher(_helion__rows, (3,)" in code
        assert f"_helion_blocked_prefix(x, out, indices_0, 2, 3, {width}," in code


def test_misaligned_view_keeps_scalar_accesses() -> None:
    x = torch.empty(513, dtype=torch.int32)[1:]
    code = cpu_bind(_flat, (x,)).to_code(_config(128))
    assert "512, 128, 1, True)" in code


def test_reverse_and_fp_scans_keep_ordinary_lowering() -> None:
    for dtype, reverse in ((torch.int32, True), (torch.float32, False)):
        bound = cpu_bind(_rows, (torch.empty((2, 512), dtype=dtype), reverse))
        assert "_helion_blocked_prefix" not in bound.to_code(_config(128))


def test_partially_overlapping_output_stays_on_original_path() -> None:
    x = torch.empty(520, dtype=torch.int32)
    bound = cpu_bind(_into, (x[:512], x[4:516]))
    assert "_helion_blocked_prefix" not in bound.to_code(_config(128))


def test_view_with_absolute_storage_offset_cannot_inherit_pointer_alignment() -> None:
    # The input base is aligned, but storage_offset=0 points four bytes past
    # a 16-byte boundary. Static tracing can normalize the fake offset to zero.
    storage = torch.empty(517, dtype=torch.int32)
    # frombuffer gives the *storage* a nonzero residue, and the sliced tensor
    # regains alignment; an ordinary slice alone would retain aligned storage.
    base = torch.frombuffer(storage.numpy(), dtype=torch.int32, offset=4)
    x = base[3:515]
    assert x.data_ptr() % 16 == 0 and base.data_ptr() % 16 == 4
    code = cpu_bind(_absolute_view, (x,)).to_code(_config(128))
    assert "_helion_blocked_prefix" not in code


def test_aot_guarded_helper_and_unversioned_fallback(tmp_path: Path) -> None:
    args = (torch.empty(512, dtype=torch.int32),)
    bound = cpu_bind(_flat, args)
    cfg = _config(128)
    code = bound.to_code(cfg)
    assert "512, 128, 4, True)" in code
    policy = CuteStructuralPolicy()
    guards, observed = export_runtime_guards(bound, args)
    model = attach_model_policy(
        "def key__flat(*args):\n    return 0\ndef autotune__flat(*args):\n    return {}\n",
        {"_flat": [cfg]},
        policy,
    )
    path = generate_standalone_file(
        "_flat",
        [code],
        model,
        tmp_path,
        structural_policy=policy,
        dispatch_keys=[(guards, _export_call_key(args), observed)],
        runtime_guard_plans=(guards,),
    )
    exported = import_path(path)._flat
    launch = Mock()
    exported(*args, _launcher=launch)
    launch.assert_called_once()
    assert launch.call_args.kwargs["block"] == (128, 1, 1)
    # The helper copies Int32 elements: a raw launch on another element
    # type is refused where the launch is marshalled.
    device_kernel, _grid, *launched = launch.call_args.args
    _validate_compiled_dtypes(device_kernel, tuple(launched))
    for position in (0, 1):
        changed = list(launched)
        changed[position] = changed[position].view(torch.float32)
        with pytest.raises(BackendUnsupported, match=f"argument {position} is"):
            _validate_compiled_dtypes(device_kernel, tuple(changed))
    shifted = torch.empty(513, dtype=torch.int32)[1:]
    launch.reset_mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        exported(shifted, _launcher=launch)
    launch.assert_not_called()
    assert "_helion_blocked_prefix" not in bound.to_code(
        helion.Config.from_dict(cfg.config | {"cute_scan_warp_totals": False})
    )
    bound.config_spec.unversioned_aot_owner = True
    fallback = bound.to_code(cfg)
    assert "_helion_blocked_prefix" not in fallback
    generate_standalone_file("_flat", [fallback], "", tmp_path)
    # A stage of that kernel is held with it.
    stage = cpu_bind(_flat, args)
    with bound.env, bound.env.suspend():
        assert stage.to_code(cfg) == fallback
    assert "_helion_blocked_prefix" in stage.to_code(cfg)


@pytest.mark.parametrize("case", ["moved", "cloned", "strided"])
def test_changed_host_layout_uses_the_ordinary_scan(case: str, tmp_path: Path) -> None:
    fn, args, _ = changed_layout_scan_case(case, torch.device("cpu"))
    bound = cpu_bind(fn, args)
    cfg = _config(128)
    code = bound.to_code(cfg)
    assert "_helion_blocked_prefix" not in code
    assert ".layout.stride[0]" in code
    if case == "strided":
        assert ".layout.stride[1]" in code

    # Export the guarded variant as well. The host runs on real tensors
    # before the launcher sees their current pointers and layouts.
    name = fn.fn.__name__
    guards, observed = export_runtime_guards(bound, args)
    policy = CuteStructuralPolicy()
    model = attach_model_policy(
        f"def key_{name}(*args):\n    return 0\ndef autotune_{name}(*args):\n    return {{}}\n",
        {name: [cfg]},
        policy,
    )
    path = generate_standalone_file(
        name,
        [code],
        model,
        tmp_path,
        structural_policy=policy,
        dispatch_keys=[(guards, _export_call_key(args), observed)],
        runtime_guard_plans=(guards,),
    )
    exported = getattr(import_path(path), name)
    launch = Mock()
    out = exported(*args, _launcher=launch)
    launch.assert_called_once()
    if case == "strided":
        assert out.stride() == (2050, 3)
    else:
        assert out.data_ptr() % 16 == 8


@pytest.mark.cpu_render(GB300, forbid_native=False)
@pytest.mark.parametrize(
    "changed_side", ["neither", "source", "destination", "inner", "pitch"]
)
def test_packet_instructions_require_the_actual_launch_layout(
    changed_side: str, tmp_path: Path
) -> None:
    def matrix(offset: int = 0, pitch: int = 1024, stride: int = 1) -> torch.Tensor:
        return torch.empty(4096, dtype=torch.int32).as_strided(
            (3, 512), (pitch, stride), offset
        )

    bound = cpu_bind(pitched_scan, (matrix(), matrix()))
    code = bound.to_code(_config(128))
    assert "512, 128, 4, False)" in code
    # The real launcher chooses its pointer types and layout from these
    # arguments. Test the same generated helper under the changed schema.
    src = matrix(
        offset=int(changed_side == "source"), stride=2 if changed_side == "inner" else 1
    )
    dst = matrix(
        offset=int(changed_side == "destination"),
        pitch=1025 if changed_side == "pitch" else 1024,
    )
    ptx = compile_offline(bound, (src, dst), code, tmp_path).ptx
    assert ("ld.global.v4.b32" in ptx) == (changed_side == "neither")
    assert ("st.global.v4.b32" in ptx) == (changed_side == "neither")
    assert "ld.global" in ptx and "st.global" in ptx


def test_host_loop_before_grid_cannot_prove_launch_layout() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def moved_inside_host_loop(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for _i in range(1):
            x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
        for _r in hl.grid(1):
            out[:] = hl.cumsum(x[:], 0, dtype=torch.int32)
        return out

    x = torch.arange(1028, dtype=torch.int32)[4:516]
    code = cpu_bind(moved_inside_host_loop, (x,)).to_code(_config(128))
    assert "_helion_blocked_prefix" not in code


@pytest.mark.cpu_render(GB300, forbid_native=False)
@pytest.mark.parametrize("case", ["width", "rank"])
def test_forced_launch_rejects_a_different_bound_scan_shape(
    case: str, tmp_path: Path
) -> None:
    args = (torch.empty(512, dtype=torch.int32), torch.empty(512, dtype=torch.int32))
    bound = cpu_bind(_into, args)
    code = bound.to_code(_config(128))
    src, dst = args
    actual = (src, dst[:256]) if case == "width" else (src.view(1, 512), dst)
    with pytest.raises(ValueError, match="blocked prefix launch does not match"):
        compile_offline(bound, actual, code, tmp_path)


def test_host_subscription_keeps_the_original_scan_when_extent_may_change() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def sliced_scan(x: torch.Tensor) -> torch.Tensor:
        view = x[:512]
        out = torch.empty_like(view)
        for _ in hl.grid(1):
            out[:] = hl.cumsum(view[:], 0, dtype=torch.int32)
        return out

    code = cpu_bind(sliced_scan, (torch.empty(1024, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code


_SCAN_WIDTH = 512


def test_extent_read_from_an_external_name_keeps_ordinary_lowering() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def reshaped_scan(x: torch.Tensor) -> torch.Tensor:
        view = x.reshape(-1, _SCAN_WIDTH)
        out = torch.empty_like(view)
        for row in hl.grid(view.size(0)):
            out[row, :] = hl.cumsum(view[row, :], 0, dtype=torch.int32)
        return out

    code = cpu_bind(reshaped_scan, (torch.empty(1536, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code


class _ScanLimits(Protocol):
    rows: int


_scan_limits = cast("_ScanLimits", ModuleType("scan_limits"))
_scan_limits.rows = 3


def test_grid_extent_from_a_module_attribute_keeps_ordinary_lowering() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def global_grid(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid(_scan_limits.rows):
            out[row, :] = hl.cumsum(x[row, :], 0, dtype=torch.int32)
        return out

    code = cpu_bind(global_grid, (torch.empty(3, 512, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code


def test_process_default_dtype_cannot_supply_the_scan_geometry() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def size_from_default(x: torch.Tensor) -> torch.Tensor:
        view = x.reshape(torch.empty(0, device=x.device).element_size(), -1)
        out = torch.empty_like(view)
        for row in hl.grid(view.size(0)):
            out[row, :] = hl.cumsum(view[row, :], 0, dtype=torch.int32)
        return out

    code = cpu_bind(size_from_default, (torch.empty(2048, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code


def test_output_side_effect_in_a_grid_bound_keeps_ordinary_lowering() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def grid_with_write(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid(torch.zeros(x.shape, dtype=x.dtype, out=x).size(0)):
            out[row, :] = hl.cumsum(x[row, :], 0, dtype=torch.int32)
        return out

    code = cpu_bind(grid_with_write, (torch.empty(3, 512, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code


def test_tensor_arithmetic_in_the_grid_bound_keeps_ordinary_lowering() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def default_promoted_grid(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid((x * 1.0).element_size()):
            out[row, :] = hl.cumsum(x[row, :], 0, dtype=torch.int32)
        return out

    rows = torch.empty((), dtype=torch.get_default_dtype()).element_size()
    code = cpu_bind(
        default_promoted_grid, (torch.empty(rows, 512, dtype=torch.int32),)
    ).to_code(_config(128))
    assert "_helion_blocked_prefix" not in code


_torch_alias = torch


def test_grid_dtype_from_a_mutable_library_alias_keeps_ordinary_lowering() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def alias_grid(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid(torch.empty(0, dtype=_torch_alias.float64).element_size()):
            out[row, :] = hl.cumsum(x[row, :], 0, dtype=torch.int32)
        return out

    code = cpu_bind(alias_grid, (torch.empty(8, 512, dtype=torch.int32),)).to_code(
        _config(128)
    )
    assert "_helion_blocked_prefix" not in code
