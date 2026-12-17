from __future__ import annotations

from dataclasses import dataclass
import re
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from helion._compiler.cute.block_scaled_prepare import preparation_source
from helion._testing import pairwise
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan as _wrapper_plan
from helion._testing.cute_nvfp4 import bind_native as _bind_native
from helion._testing.cute_nvfp4 import native_config as _native_config

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class _ByteArray:
    values: bytearray
    counts: list[int]
    width: int = 1
    sign_extend: bool = False

    @property
    def iterator(self) -> _ByteArray:
        return self

    def __getitem__(self, index: int) -> int:
        start = int(index) * self.width
        assert start >= 0 and start + self.width <= len(self.values)
        return int.from_bytes(
            self.values[start : start + self.width],
            "little",
            signed=self.sign_extend,
        )

    def __setitem__(self, index: int, value: int) -> None:
        start = int(index) * self.width
        assert start >= 0 and start + self.width <= len(self.values)
        self.values[start : start + self.width] = value.to_bytes(self.width, "little")
        for offset in range(start, start + self.width):
            self.counts[offset] += 1


def _execute_preparation(
    plan: dict[str, object],
    inputs: tuple[object, ...],
    *,
    sign_extended_loads: bool = False,
) -> _ByteArray:
    """Run the generated preparation on the CPU, one block at a time.

    Every block runs its 256 threads as Python threads so a tiled side's
    ``cute.arch.sync_threads()`` barriers and block-shared ``alloc_smem``
    buffer behave as on the device.
    """

    def uint8(value: int) -> int:
        return int(value) & 255

    def uint64(value: int) -> int:
        return int(value) & ((1 << 64) - 1)

    def int32(value: int) -> int:
        value = int(value) & ((1 << 32) - 1)
        return value if value < 1 << 31 else value - (1 << 32)

    def recast(pointer: _ByteArray, *, dtype: Callable[[int], int]) -> _ByteArray:
        width = {uint64: 8, uint32: 4}.get(dtype, 1)
        return _ByteArray(pointer.values, pointer.counts, width, pointer.sign_extend)

    def uint32(value: int) -> int:
        return int(value) & 0xFFFFFFFF

    local = threading.local()
    block_state: dict[str, Any] = {}

    def alloc_smem(dtype: Callable[[int], int], size: int) -> _ByteArray:
        with block_state["lock"]:
            if "smem" not in block_state:
                block_state["smem"] = _ByteArray(bytearray(size), [0] * size)
        return block_state["smem"]

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            Int64=int,
            Int32=int32,
            Uint8=uint8,
            Uint32=uint32,
            Uint64=uint64,
            Float32=float,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            kernel=lambda function: function,
            jit=lambda function: function,
            Tensor=_ByteArray,
            make_layout=lambda shape: shape,
            make_tensor=lambda pointer, layout: pointer,
            recast_ptr=recast,
            arch=SimpleNamespace(
                block_idx=lambda: (block_state["block"],),
                thread_idx=lambda: (local.thread,),
                alloc_smem=alloc_smem,
                sync_threads=lambda: block_state["barrier"].wait(),
                griddepcontrol_launch_dependents=lambda: None,
            ),
        ),
        "CUstream": object,
    }
    source = preparation_source(plan)
    exec(compile(source, "<cpu-preparation>", "exec"), namespace)
    arrays = []
    for tensor in inputs[:4]:
        assert isinstance(tensor, torch.Tensor)
        raw = tensor.view(torch.uint8).reshape(-1).tolist()
        arrays.append(
            _ByteArray(bytearray(raw), [0] * len(raw), sign_extend=sign_extended_loads)
        )
    size = plan["workspace_bytes"]
    assert isinstance(size, int)
    output = _ByteArray(bytearray([165] * size), [0] * size)
    grid = int(re.search(r"launch\(grid=\((\d+),", source).group(1))  # pyrefly: ignore[missing-attribute]
    threads = 256
    errors: list[BaseException] = []

    def run(thread: int) -> None:
        local.thread = thread
        try:
            namespace["_prepare"](*arrays, output)
        except BaseException as error:
            errors.append(error)
            # Release the other threads of a block stuck at a barrier.
            block_state["barrier"].abort()

    for block in range(grid):
        block_state.clear()
        block_state.update(
            block=block, lock=threading.Lock(), barrier=threading.Barrier(threads)
        )
        workers = [
            threading.Thread(target=run, args=(thread,)) for thread in range(threads)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        if errors:
            raise errors[0]
    return output


def _unpack_scales(raw: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    return (
        raw.reshape(rows // 128, groups // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, groups)
    )


# The kernel kind and its row block, the scale-input layout, the rhs tile
# padding and the k padding with its partial-tile tails each take their own
# branch of the preparation; all-pairs rows cover every interaction of them.
@pytest.mark.parametrize(
    ("prepare_rows", "generic", "bn", "groups_bk"),
    pairwise(
        prepare_rows=(("tiled", 32), ("tiled", 16), ("linear", 32)),
        generic=(False, True),
        bn=(128, 256),
        groups_bk=((1, 64), (3, 64), (5, 64), (5, 256), (17, 256)),
    ),
)
def test_exact_preparation_covers_every_byte_once_and_zeroes_physical_padding(
    prepare_rows: tuple[str, int],
    generic: bool,
    bn: int,
    groups_bk: tuple[int, int],
) -> None:
    prepare, rows = prepare_rows
    groups, bk = groups_bk
    m, n = 7, 9
    bound, inputs = _bind_native((m, groups, n), generic=generic, static=False)
    for index, tensor in enumerate(inputs[:4]):
        assert isinstance(tensor, torch.Tensor)
        tensor.view(torch.uint8).reshape(-1).copy_(
            ((torch.arange(tensor.numel()) * (13 + 4 * index) + 127) % 256).to(
                torch.uint8
            )
        )
    with cpu_target():
        plan = _wrapper_plan(
            bound.to_code(
                _native_config(
                    cute_scaled_tile_k=bk,
                    cute_scaled_tile_n=bn,
                    cute_scaled_prepare=prepare,
                    cute_scaled_prepare_rows=rows,
                )
            )
        )
    assert plan["prepare"] == prepare
    assert plan["prepare_rows"] == rows
    source = preparation_source(plan)
    assert ("alloc_smem" in source) is (prepare == "tiled")
    assert "griddepcontrol" not in source
    assert "griddepcontrol_launch_dependents()" in preparation_source(
        {**plan, "pdl": True}
    )
    result = _execute_preparation(plan, inputs)
    assert set(result.counts) == {1}
    padded_groups = (groups * 16 + bk - 1) // bk * (bk // 16)
    raw = torch.frombuffer(result.values, dtype=torch.uint8)
    lhs_data_bytes = 128 * padded_groups * 8
    rhs_data_bytes = bn * padded_groups * 8
    scale_start = lhs_data_bytes + rhs_data_bytes
    for side, rows, padded_rows, q_offset, sf_offset in (
        (0, m, 128, 0, scale_start),
        (1, n, bn, lhs_data_bytes, scale_start + 128 * padded_groups),
    ):
        data_bytes = padded_rows * padded_groups * 8
        scale_bytes = padded_rows * padded_groups
        packed = raw[q_offset : q_offset + data_bytes].reshape(
            padded_rows, padded_groups, 8
        )
        scales = _unpack_scales(
            raw[sf_offset : sf_offset + scale_bytes], padded_rows, padded_groups
        )
        original_q = cast("torch.Tensor", inputs[side]).view(torch.uint8)
        if side:
            original_q = original_q.permute(2, 0, 1)
        original_sf = cast("torch.Tensor", inputs[2 + side]).view(torch.uint8)
        if generic:
            if side:
                original_sf = original_sf.T
        else:
            original_sf = _unpack_scales(
                original_sf, (rows + 127) // 128 * 128, (groups + 3) // 4 * 4
            )[:rows, :groups]
        expected_q = torch.zeros_like(packed)
        expected_sf = torch.zeros_like(scales)
        expected_q[:rows, :groups] = original_q ^ ((original_sf >> 7) * 136).unsqueeze(
            -1
        )
        expected_sf[:rows, :groups] = original_sf & 127
        assert torch.equal(packed, expected_q)
        assert torch.equal(scales, expected_sf)


def test_preparation_reloads_mutated_contents() -> None:
    bound, inputs = _bind_native((7, 3, 9))
    with cpu_target():
        plan = _wrapper_plan(bound.to_code(_native_config()))
    for tensor in inputs[:4]:
        assert isinstance(tensor, torch.Tensor)
        tensor.view(torch.uint8).fill_(0)
    before = _execute_preparation(plan, inputs)
    cast("torch.Tensor", inputs[0]).view(torch.uint8).fill_(0x76)
    cast("torch.Tensor", inputs[2]).view(torch.uint8).fill_(0xB8)
    after = _execute_preparation(plan, inputs)
    assert before.values != after.values
    assert set(before.counts) == set(after.counts) == {1}


@pytest.mark.parametrize("scale_bits", [128, 184, 255])
def test_byte_packing_ignores_sign_extension_of_narrow_loads(scale_bits: int) -> None:
    bound, inputs = _bind_native((7, 3, 9))
    with cpu_target():
        plan = _wrapper_plan(bound.to_code(_native_config()))
    for tensor in inputs[:2]:
        assert isinstance(tensor, torch.Tensor)
        tensor.view(torch.uint8).fill_(0xA2)
    for tensor in inputs[2:4]:
        assert isinstance(tensor, torch.Tensor)
        tensor.view(torch.uint8).fill_(scale_bits)
    expected = _execute_preparation(plan, inputs)
    extended = _execute_preparation(plan, inputs, sign_extended_loads=True)
    assert extended.values == expected.values
    assert extended.counts == expected.counts


def test_host_workspace_is_fresh_per_invocation_and_replacement_inputs_are_forwarded() -> (
    None
):
    bound, inputs = _bind_native((7, 3, 9))
    calls = []

    def capture(kernel: object, grid: object, *args: object, **kwargs: object) -> None:
        calls.append(args)

    with cpu_target():
        source = bound.to_code(_native_config())
        plan = _wrapper_plan(source)
        module = PyCodeCache.load(source)
        module._nvfp4_w4a4_matmul_kernel(*inputs, _launcher=capture)
        replacements = tuple(
            torch.empty_like(value) if isinstance(value, torch.Tensor) else value
            for value in inputs
        )
        module._nvfp4_w4a4_matmul_kernel(*replacements, _launcher=capture)
    assert len(calls) == 2
    workspace_index = plan["workspace_idx"]
    lhs_index = plan["lhs_idx"]
    assert isinstance(workspace_index, int) and isinstance(lhs_index, int)
    assert calls[0][workspace_index] is not calls[1][workspace_index]
    assert calls[0][lhs_index] is inputs[0]
    assert calls[1][lhs_index] is replacements[0]


def test_under_aligned_qword_and_fused_sources_are_staged() -> None:
    """The linear preparation's qword fast path and the fused consumer's TMA
    read a side from its base address as 8- or 16-byte words: the launcher
    stages (clones) such an input when its storage is under-aligned, and
    leaves the byte-wise sides alone."""
    from helion.runtime.cute.launcher import _cute_stage_under_aligned_operands
    from helion.runtime.cute.launcher import _cute_staged_plan_operands

    plan = {
        "kind": "block_scaled_mma",
        "lhs_idx": 0,
        "rhs_idx": 1,
        "lhs_scale_idx": 2,
        "rhs_scale_idx": 3,
        "prepare": "linear",
        "lhs_qword_address": "cutlass.Int64(row) * 512 + cutlass.Int64(group) * 8",
        "rhs_qword_address": None,
    }
    linear = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    assert _cute_staged_plan_operands(linear) == ((0, False),)
    fused = SimpleNamespace(_helion_cute_wrapper_plans=[dict(plan, prepare="fused")])
    assert {index for index, _ in _cute_staged_plan_operands(fused)} == {0, 1, 2, 3}
    tiled = SimpleNamespace(
        _helion_cute_wrapper_plans=[dict(plan, prepare="tiled", lhs_qword_address=None)]
    )
    assert _cute_staged_plan_operands(tiled) == ()
    base = torch.zeros(64, dtype=torch.uint8)
    shifted = base[1:]
    assert shifted.data_ptr() % 8 == 1
    staged = _cute_stage_under_aligned_operands(linear, (shifted, base, base, base))
    assert staged is not None
    arguments, copy_backs = staged
    assert arguments[0].data_ptr() % 16 == 0 and arguments[0] is not shifted
    assert arguments[1] is base and copy_backs == []
    # The byte-wise side needs no alignment.
    assert (
        _cute_stage_under_aligned_operands(linear, (base, shifted, base, base)) is None
    )
