"""CPU codegen tests: which statements a rolled reduction's packet load may pass.

A looped reduction lowers each 16- or 32-bit row it reads along the
reduction dim as one packet per lane, hoisted above the lane's constexpr
V-loop (``memory_ops._cute_register_unroll_vec_hoist``), so the packet loads
before every statement the V-loop body already holds.  The proof
(``_cute_looped_unroll_uniform_definitions``) admits register computations
and loads there, and:

- a packet store's per-lane append: the store flushes after the V-loop, so the
  packet stays ahead of it either way;
- a read-after-write barrier ordering another tensor's stores, when no write
  in the kernel can alias the loaded tensor.

Under ``cute_bool_byte_packets``, bool rows load as byte packets
(``_CUTE_VECTOR_UNROLL_BYTE_DTYPES``): one integer of V bytes per lane, each
element a byte compared against zero.

``scaled_workspace_reload`` is T5's softmax-dropout backward in miniature: its
first sweep stores the workspace before it reads ``grad`` and ``keep``, its
second reads the workspace back behind the barrier and ``grad`` and ``keep``
again.
"""

from __future__ import annotations

import ast
import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.memory_ops import bool_reduction_row_blocks
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_sweep_kernels import scaled_workspace_config
from helion._testing.cute_sweep_kernels import scaled_workspace_reload
from helion.autotuner.config_spec import ReductionLoopSpec
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_ROWS, _N = 8, 4096


def _inplace_scaled_reload(
    x: torch.Tensor, grad: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    """``scaled_workspace_reload`` writing its result over ``grad``."""
    rows, n = x.shape
    ws = torch.empty([rows, n], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        ws[tile_r, :] = v * v
        scaled = grad[tile_r, :].to(torch.float32) * (
            keep[tile_r, :].to(torch.float32) * 1.1111111111111112
        )
        total = torch.sum(scaled * v, dim=-1, keepdim=True)
        grad[tile_r, :] = (ws[tile_r, :] * scaled - total).to(grad.dtype)
    return grad


@functools.cache
def _bound(fn: Callable[..., torch.Tensor]) -> BoundKernel:
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    args = (
        torch.empty(_ROWS, _N, dtype=torch.bfloat16),
        torch.empty(_ROWS, _N, dtype=torch.bfloat16),
        torch.empty(_ROWS, _N, dtype=torch.bool),
    )
    with mock_cuda_unavailable():
        return cpu_bind(kernel, args)


@functools.cache
def _code(
    fn: Callable[..., torch.Tensor] = scaled_workspace_reload,
    reloads: str = "auto",
    bool_byte_packets: bool = False,
) -> str:
    """The kernel at 1024-element chunks, 128 threads, V2."""
    bound = _bound(fn)
    config = scaled_workspace_config(
        bound.config_spec, reloads, bool_byte_packets=bool_byte_packets
    )
    with mock_cuda_unavailable():
        return bound.to_code(config)


def _sweep_nodes(
    fn: Callable[..., torch.Tensor] = scaled_workspace_reload,
    reloads: str = "auto",
    bool_byte_packets: bool = False,
) -> tuple[list[ast.stmt], ast.For, ast.For]:
    """The kernel's body and its reduce and consume sweeps in ``_code``."""
    tree = ast.parse(_code(fn, reloads, bool_byte_packets))
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    reduce, consume = (
        node
        for node in kernel.body
        if isinstance(node, ast.For) and ast.unparse(node.target) == "roffset_1"
    )
    return kernel.body, reduce, consume


def _sweeps(
    fn: Callable[..., torch.Tensor] = scaled_workspace_reload,
    reloads: str = "auto",
    bool_byte_packets: bool = False,
) -> tuple[str, str]:
    """The reduce and consume sweeps of ``_code``."""
    _body, reduce, consume = _sweep_nodes(fn, reloads, bool_byte_packets)
    return ast.unparse(reduce), ast.unparse(consume)


def _barrier_ahead_of_the_consume_sweep(
    fn: Callable[..., torch.Tensor] = scaled_workspace_reload,
) -> bool:
    """Whether the reload's barrier stands once, between the two sweeps
    (``hoist_reload_barriers`` moves it there, behind every pass that gave
    the consume sweep's loads their form behind it)."""
    body, reduce, consume = _sweep_nodes(fn)
    before = ast.unparse(body[body.index(consume) - 1])
    return (
        before == "cute.arch.sync_threads()"
        and body.index(reduce) < body.index(consume) - 1
        and "cute.arch.sync_threads()" not in ast.unparse(consume)
    )


def _loads(sweep: str, tensor: str) -> tuple[int, int]:
    """(packet loads, scalar loads) of ``tensor`` in one sweep's code."""
    packets = scalars = 0
    for node in ast.walk(ast.parse(sweep)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if ast.unparse(func) == "cute.arch.load":
            packets += f"{tensor}.iterator" in ast.unparse(node.args[0])
        elif isinstance(func, ast.Attribute) and func.attr == "load":
            scalars += f"{tensor}.iterator" in ast.unparse(func.value)
    return packets, scalars


def test_packet_passes_a_packet_store_append() -> None:
    # The workspace store's append precedes ``grad`` in the V-loop; ``grad``
    # still loads as one packet per lane above it.
    reduce, _consume = _sweeps()
    assert "_reduction_store_vals_0.append(" in reduce
    assert _loads(reduce, "grad") == (1, 0)


def test_read_only_packet_passes_the_raw_barrier() -> None:
    # The barrier orders the workspace stores before its reload, which stays
    # per element behind it; ``grad``, which nothing writes, loads as packets.
    _reduce, consume = _sweeps()
    assert _barrier_ahead_of_the_consume_sweep()
    assert _loads(consume, "grad") == (1, 0)
    assert _loads(consume, "ws") == (0, 1)


def test_written_tensor_stays_behind_the_raw_barrier() -> None:
    # Over a ``grad`` the kernel writes, the consume sweep keeps its loads per
    # element behind the barrier; the reduce sweep, where no barrier precedes
    # them, still loads packets.
    reduce, consume = _sweeps(_inplace_scaled_reload)
    assert _loads(reduce, "grad") == (1, 0)
    assert _barrier_ahead_of_the_consume_sweep(_inplace_scaled_reload)
    assert _loads(consume, "grad") == (0, 1)


_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@helion.kernel(**_KERNEL)
def _two_updates_in_a_while_loop(x: torch.Tensor, y: torch.Tensor, n: int) -> None:
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < n:
            x[i, 0, :] = x[i, 0, :] + y[i, :]
            x[i, 0, :] = x[i, 0, :] * 2
            step = step + 1


@helion.kernel(**_KERNEL)
def _two_updates_in_a_branch_of_the_config(
    x: torch.Tensor, y: torch.Tensor, n: int
) -> None:
    for i in hl.tile(y.size(0)):
        if i.block_size == 1:
            x[i, 0, :] = x[i, 0, :] + y[i, :]
            x[i, 0, :] = x[i, 0, :] * 2


@helion.kernel(**_KERNEL)
def _an_update_beside_another_row(x: torch.Tensor, y: torch.Tensor, n: int) -> None:
    second = x[:, 1:]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < n:
            x[i, 0, :] = x[i, 0, :] + y[i, :]
            y[i, :] = second[i, 0, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _an_update_beside_a_store_that_keeps_its_packet(
    x: torch.Tensor, y: torch.Tensor, n: int
) -> None:
    rows = x.view(3, 128)
    first, ahead = rows[:, :64], rows[:, 1:65]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < n:
            following = ahead[i, :]
            first[i, :] = y[i, :]
            y[i, :] = y[i, :] + following
            y[i, :] = y[i, :] * 2
            step = step + 1


# One vector loop for the row, without the passes that repeat its accesses.
_WHOLE_ROWS = {
    "block_sizes": [1],
    "num_threads": [1, 16],
    "reduction_loops": [64],
    "cute_vector_widths": [4, 4],
    "cute_pair_lane_math": False,
}


def _accesses(code: str, *tensors: str) -> str:
    """What the kernel loads and stores of ``tensors``, in the order of its code."""
    found = []
    for line in code[code.index("def _helion_") :].splitlines():
        if not any(f"{tensor}.iterator" in line for tensor in tensors):
            continue
        packet = "VectorType" in line or "_cute_store_u32_vec(" in line
        store = "_cute_store_u32_vec(" in line or ".store(" in line
        found.append(("packet " if packet else "") + ("store" if store else "load"))
    return ", ".join(found)


# Each kernel with its accesses of some tensors in the order of the code. A packet for the
# second load would hold the row from before the first store.
_UPDATED_TWICE = "packet load, store, load, packet store"
_ROWS_BEHIND_A_STORE = [
    (_two_updates_in_a_while_loop, {("x",): _UPDATED_TWICE}),
    (_two_updates_in_a_branch_of_the_config, {("x",): _UPDATED_TWICE}),
    # The store reaches no element of the other row, which keeps its packet.
    (
        _an_update_beside_another_row,
        {("x", "second"): "packet load, packet load, packet store"},
    ),
    # ``first`` can't leave its packet, as lane 0 loads what lane 1 stores there. That
    # does not keep the first store of ``y`` in one.
    (
        _an_update_beside_a_store_that_keeps_its_packet,
        {("first",): "packet store", ("y",): _UPDATED_TWICE},
    ),
]


@pytest.mark.parametrize(("kernel", "accesses"), _ROWS_BEHIND_A_STORE)
def test_a_row_loads_behind_its_store(
    kernel: helion.Kernel, accesses: dict[tuple[str, ...], str]
) -> None:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.empty(3, 2, 64), torch.empty(3, 64), 1))
        code = bound.to_code(helion.Config.from_dict(_WHOLE_ROWS))
    for tensors, expected in accesses.items():
        assert _accesses(code, *tensors) == expected, code


@helion.kernel(**_KERNEL)
def _a_row_beside_the_next_packets(rows: torch.Tensor, y: torch.Tensor) -> None:
    x = rows[:, :64]
    ahead = rows[:, 4:68]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = -x[i, :]
            y[i, :] = torch.abs(x[i, :] - ahead[i, :])
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_row_beside_the_next_one(rows: torch.Tensor, y: torch.Tensor) -> None:
    x = rows[:4]
    ahead = rows[1:]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = -x[i, :]
            y[i, :] = torch.abs(x[i, :] - ahead[i, :])
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_row_beside_its_words(rows: torch.Tensor, y: torch.Tensor) -> None:
    halves = rows[:, :64]
    words = rows.view(torch.int32)
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            halves[i, :] = -halves[i, :]
            y[i, :] = words[i, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_row_beside_another_argument(
    x: torch.Tensor, other: torch.Tensor, y: torch.Tensor
) -> None:
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = -x[i, :]
            y[i, :] = x[i, :] - other[i, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_row_that_the_launch_picks(x: torch.Tensor, y: torch.Tensor, n: int) -> None:
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, 0, :] = -x[i, 0, :]
            y[i, :] = x[i, n, :]
            step = step + 1


@helion.kernel(**{**_KERNEL, "static_shapes": False})
def _a_plane_whose_rows_may_overlap(x: torch.Tensor, y: torch.Tensor) -> None:
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, 0, :] = -x[i, 0, :]
            y[i, :] = x[i, 1, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_view_at_an_offset_of_the_storage(x: torch.Tensor, y: torch.Tensor) -> None:
    second = x.as_strided((3, 64), (128, 1), 64)
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = -x[i, :]
            y[i, :] = second[i, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_slice_at_an_offset_of_the_storage(rows: torch.Tensor, y: torch.Tensor) -> None:
    start = 64 - rows.storage_offset() // 4
    first, second = rows[:, :64], rows[:, start : start + 64]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            first[i, :] = -first[i, :]
            y[i, :] = second[i, :]
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_reload_with_a_cache_hint(x: torch.Tensor, y: torch.Tensor) -> None:
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = -x[i, :]
            y[i, :] = hl.load(x, [i, slice(None)], eviction_policy="evict_last")
            step = step + 1


@helion.kernel(**_KERNEL)
def _a_row_behind_the_next_elements(
    rows: torch.Tensor, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor
) -> None:
    x, ahead = rows[:, : y.size(1)], rows[:, 1 : y.size(1) + 1]
    for i in hl.tile(y.size(0)):
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            z[i, :] = ahead[i, :]
            x[i, :] = y[i, :]
            w[i, :] = x[i, :]
            step = step + 1


def _rows_of(columns: int) -> tuple[torch.Tensor, ...]:
    return torch.empty(3, 72), *(torch.empty(3, columns) for _ in range(3))


_X = torch.empty(3, 64)


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        # Lane 0 loads what lane 4 stores, in the next pass of the lane loop.
        pytest.param(
            _a_row_beside_the_next_packets,
            (torch.empty(3, 72), torch.empty(3, 64)),
            id="the_next_packets",
        ),
        # The next row of the tile stores what this one loads.
        pytest.param(
            _a_row_beside_the_next_one,
            (torch.empty(5, 64), torch.empty(4, 64)),
            id="the_next_row",
        ),
        pytest.param(
            _a_row_beside_its_words,
            (
                torch.empty(3, 128, dtype=torch.float16),
                torch.empty(3, 64, dtype=torch.int32),
            ),
            id="wider_elements",
        ),
        # Nothing but the addresses of the call tells that the two are one.
        pytest.param(
            _a_row_beside_another_argument,
            (_X, _X.view_as(_X), torch.empty(3, 64)),
            id="another_argument",
        ),
        # ``n`` may be 0.
        pytest.param(
            _a_row_that_the_launch_picks,
            (torch.empty(3, 2, 64), torch.empty(3, 64), 1),
            id="a_row_that_the_launch_picks",
        ),
        # A call may hand over planes that begin 4 elements apart.
        pytest.param(
            _a_plane_whose_rows_may_overlap,
            (torch.empty(300).as_strided((3, 2, 64), (68, 4, 1)), torch.empty(3, 64)),
            id="rows_that_overlap",
        ),
        # The rows of ``x`` begin 4 elements into the storage, and end in ``second``.
        pytest.param(
            _a_view_at_an_offset_of_the_storage,
            (torch.empty(400).as_strided((3, 64), (128, 1), 4), torch.empty(3, 64)),
            id="an_offset_of_the_storage",
        ),
        # The trace has ``rows`` at the start of its storage, the launch 4 elements on.
        pytest.param(
            _a_slice_at_an_offset_of_the_storage,
            (torch.empty(388)[4:].view(3, 128), torch.empty(3, 64)),
            id="a_slice_at_an_offset",
        ),
        # Lane 0 has to load what lane 1 stores before that.
        pytest.param(
            _a_row_behind_the_next_elements, _rows_of(64), id="the_next_elements"
        ),
        # The last chunk has a store for each element behind the packets.
        pytest.param(_a_row_behind_the_next_elements, _rows_of(70), id="a_last_chunk"),
        # The lane checks know the element of a load with a hint only if no other one
        # lies at its address. The last 4 of each row are the first ones of the next.
        pytest.param(
            _a_reload_with_a_cache_hint,
            (torch.empty(184).as_strided((3, 64), (60, 1)), torch.empty(3, 64)),
            id="a_cache_hint",
        ),
    ],
)
def test_a_row_that_may_miss_the_store_is_refused(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> None:
    config = helion.Config.from_dict({**_WHOLE_ROWS, "block_sizes": [4]})
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        with pytest.raises(exc.BackendUnsupported, match="barrier order"):
            bound.to_code(config)


def test_an_element_with_a_cache_hint_loads_behind_its_store() -> None:
    config = helion.Config.from_dict({**_WHOLE_ROWS, "block_sizes": [4]})
    with mock_cuda_unavailable():
        bound = cpu_bind(_a_reload_with_a_cache_hint, (_X, torch.empty(3, 64)))
        code = bound.to_code(config)
    assert _accesses(code, "x") == "packet load, store, load"


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_element_with_a_cache_hint_matches_eager() -> None:
    x, y = torch.randn(3, 64, device=DEVICE), torch.empty(3, 64, device=DEVICE)
    expected = -x
    config = helion.Config.from_dict({**_WHOLE_ROWS, "block_sizes": [4]})
    _a_reload_with_a_cache_hint.bind((x, y)).compile_config(config)(x, y)
    assert torch.equal(x, expected)
    assert torch.equal(y, expected)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("kernel", [kernel for kernel, _ in _ROWS_BEHIND_A_STORE])
def test_a_row_behind_its_store_matches_eager(kernel: helion.Kernel) -> None:
    x = torch.arange(3 * 2 * 64, device=DEVICE, dtype=torch.float32).view(3, 2, 64)
    y = torch.ones(3, 64, device=DEVICE)
    first, second, ones = x[:, 0].clone(), x[:, 1].clone(), y.clone()
    if kernel is _an_update_beside_another_row:
        rows, others = first + 1, second
    elif kernel is _an_update_beside_a_store_that_keeps_its_packet:
        rows, others = ones, (ones + x.view(3, 128)[:, 1:65]) * 2
    else:
        rows, others = (first + 1) * 2, ones
    # One thread a row: nothing orders two that load and store the same elements through
    # two views.
    config = helion.Config.from_dict({**_WHOLE_ROWS, "num_threads": [1, 1]})
    kernel.bind((x, y, 1)).compile_config(config)(x, y, 1)
    torch.testing.assert_close(x, torch.stack((rows, second), 1), rtol=0, atol=0)
    torch.testing.assert_close(y, others, rtol=0, atol=0)


def _two_loop_raw_hoist(
    x: torch.Tensor,
    scale: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """Two sibling inner ``hl.tile`` loops where loop 1 writes ``out0`` and
    loop 2 reads ``out0`` back while writing only disjoint ``out1``."""
    for tile_b in hl.tile(x.size(0), block_size=1):
        for tile_n in hl.tile(x.size(1)):
            out0[tile_b, tile_n] = x[tile_b, tile_n] * 2.0
        for tile_n in hl.tile(x.size(1)):
            out1[tile_b, tile_n] = out0[tile_b, tile_n] + scale[tile_b, tile_n]


def _two_loop_raw_aliased(
    x: torch.Tensor,
    scale: torch.Tensor,
    out0: torch.Tensor,
) -> None:
    """Loop 2 both reads and overwrites ``out0``, so its RAW barrier cannot
    hoist above loop 2."""
    for tile_b in hl.tile(x.size(0), block_size=1):
        for tile_n in hl.tile(x.size(1)):
            out0[tile_b, tile_n] = x[tile_b, tile_n] * 2.0
        for tile_n in hl.tile(x.size(1)):
            out0[tile_b, tile_n] = out0[tile_b, tile_n] + scale[tile_b, tile_n]


def test_sibling_tile_loop_raw_barrier_hoists_only_when_loop_writes_disjoint() -> None:
    # Disjoint loop 2 hoists ``sync_threads()`` above loop 2 (zero barriers
    # inside either ``for`` loop) and vectorizes ``out0`` loads in loop 2.
    k_disjoint = helion.kernel(_two_loop_raw_hoist, backend="cute", static_shapes=True)
    args_d = (
        torch.empty(4, 4096, dtype=torch.float32),
        torch.empty(4, 4096, dtype=torch.float32),
        torch.empty(4, 4096, dtype=torch.float32),
        torch.empty(4, 4096, dtype=torch.float32),
    )
    with mock_cuda_unavailable():
        bound_d = cpu_bind(k_disjoint, args_d)
        cfg_d = bound_d.config_spec.normalized_config(
            helion.Config(
                block_sizes=[512, 512],
                num_threads=[128, 128],
                cute_vector_widths=[1, 4, 4],
            )
        )
        code_d = bound_d.to_code(cfg_d)
    assert code_d.count("cute.arch.sync_threads()") == 1, code_d
    tree_d = ast.parse(code_d)
    kdef_d = next(
        n
        for n in tree_d.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loops_d = [n for n in kdef_d.body if isinstance(n, ast.For)]
    assert len(loops_d) == 2
    assert all("cute.arch.sync_threads()" not in ast.unparse(lp) for lp in loops_d), (
        code_d
    )
    assert "cute.arch.load(out0.iterator" in ast.unparse(loops_d[1]), code_d

    # When loop 2 writes ``out0`` itself, the barrier stays inside loop 2.
    k_alias = helion.kernel(_two_loop_raw_aliased, backend="cute", static_shapes=True)
    args_a = (
        torch.empty(4, 4096, dtype=torch.float32),
        torch.empty(4, 4096, dtype=torch.float32),
        torch.empty(4, 4096, dtype=torch.float32),
    )
    with mock_cuda_unavailable():
        bound_a = cpu_bind(k_alias, args_a)
        cfg_a = bound_a.config_spec.normalized_config(
            helion.Config(
                block_sizes=[512, 512],
                num_threads=[128, 128],
                cute_vector_widths=[1, 4, 4],
            )
        )
        code_a = bound_a.to_code(cfg_a)
    tree_a = ast.parse(code_a)
    kdef_a = next(
        n
        for n in tree_a.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    loops_a = [n for n in kdef_a.body if isinstance(n, ast.For)]
    assert any("cute.arch.sync_threads()" in ast.unparse(lp) for lp in loops_a), code_a


def _two_loop_raw_beside_a_view(
    x: torch.Tensor,
    scale: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """Loop 2 writes ``out1``, and through a longer view of it also ``out0``."""
    longer = out1.as_strided((4, 4096), (4096, 1))
    for tile_b in hl.tile(x.size(0), block_size=1):
        for tile_n in hl.tile(x.size(1)):
            out0[tile_b, tile_n] = x[tile_b, tile_n] * 2.0
        for tile_n in hl.tile(x.size(1)):
            value = out0[tile_b, tile_n] + scale[tile_b, tile_n]
            longer[tile_b, tile_n] = value
            out1[tile_b, tile_n] = value


@pytest.mark.parametrize(
    ("kernel", "hoisted"),
    [(_two_loop_raw_hoist, True), (_two_loop_raw_beside_a_view, False)],
    ids=["halves", "halves_and_a_longer_view"],
)
def test_raw_barrier_hoists_above_a_loop_that_writes_the_other_half(
    kernel: Callable[..., None], hoisted: bool
) -> None:
    # out0 and out1 share no element of their buffer.  The check asks for one
    # tensor of each storage that loop 2 writes, here out1.
    buffer = torch.empty(4, 8192)
    args = (*torch.empty(2, 4, 4096), buffer[:, :4096], buffer[:, 4096:])
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(kernel, backend="cute", static_shapes=True), args
        )
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[512, 512],
                    num_threads=[128, 128],
                    cute_vector_widths=[1, 4, 4],
                )
            )
        )
    device = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    first, second = [
        at for at, node in enumerate(device.body) if isinstance(node, ast.For)
    ]
    barriers = [
        at
        for at, node in enumerate(device.body)
        if "cute.arch.sync_threads()" in ast.unparse(node)
    ]
    assert code.count("cute.arch.sync_threads()") == len(barriers) == 1, code
    assert (first < barriers[0] < second) if hoisted else barriers == [second], code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_sibling_tile_loop_raw_barrier_hoist_matches_eager() -> None:
    """GPU numerics check for hoisting a sibling ``hl.tile`` loop's RAW
    barrier into ``outer_prefix``."""
    torch.manual_seed(0)
    a = torch.randn(4, 4096, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(4, 4096, device=DEVICE, dtype=torch.bfloat16)
    mid = torch.empty_like(a)
    dst = torch.empty_like(a)
    k = helion.kernel(
        _two_loop_raw_hoist, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = k.bind((a, b, mid, dst))
    cfg = bound.config_spec.normalized_config(
        helion.Config(
            block_sizes=[1024, 1024],
            num_threads=[128, 128],
            cute_vector_widths=[1, 8, 8],
        )
    )
    code = bound.to_code(cfg)
    assert code.count("cute.arch.sync_threads()") == 1, code
    bound.compile_config(cfg)(a, b, mid, dst)
    expected_mid = (a.float() * 2.0).to(torch.bfloat16)
    expected_dst = (expected_mid.float() + b.float()).to(torch.bfloat16)
    torch.testing.assert_close(mid, expected_mid)
    torch.testing.assert_close(dst, expected_dst)


def test_register_reloads_serve_the_consume_sweep_from_the_packets() -> None:
    # With register reloads the consume sweep reads the reduce sweep's
    # ``grad`` packets, and its ``keep`` byte packets in their ``Uint16``
    # carrier, from fragments instead of loading them again.
    reduce, consume = _sweeps(reloads="register", bool_byte_packets=True)
    assert _loads(reduce, "grad") == (1, 0)
    assert _loads(reduce, "keep") == (1, 0)
    assert _loads(consume, "grad") == (0, 0)
    assert _loads(consume, "keep") == (0, 0)
    assert "_fuse_cache_" in consume
    # The consume sweep's ``keep`` packet is a read of a fragment holding one
    # 2-byte packet per lane (4 chunks of 4 lanes).
    match = re.search(r"_unroll_vec_\d+ = (_fuse_cache_\d+)\[", consume)
    assert match is not None, consume
    assert f"{match.group(1)} = cute.make_rmem_tensor(16, cutlass.Uint16)" in _code(
        scaled_workspace_reload, "register", True
    )


@functools.cache
def _mask_sum_config(
    spec: ConfigSpec, vec_width: int, reduction_loop: int | None, threads: int = 64
) -> helion.Config:
    """``threads`` threads on the row of ``_mask_sum``, rolled in
    ``reduction_loop``-element chunks or persistent, under
    ``cute_bool_byte_packets``."""
    (rdim,) = spec.reduction_loops.valid_block_ids()
    return helion.Config(
        block_sizes=[1],
        reduction_loops=[reduction_loop],
        num_threads=[
            threads if block_id == rdim else 1
            for block_id in spec.num_threads.valid_block_ids()
        ],
        cute_vector_widths=[
            vec_width if block_id == rdim else 1
            for block_id in spec.cute_vector_widths.valid_block_ids()
        ],
        cute_bool_byte_packets=True,
    )


def _mask_sum_code(
    n: int, vec_width: int, reduction_loop: int | None, threads: int = 64
) -> str:
    """``mask[tile_r, :].to(torch.float32).sum(-1)`` over 8 x ``n`` bools
    (``_mask_sum_config``)."""
    bound = _mask_sum_bound(n)
    config = _mask_sum_config(bound.config_spec, vec_width, reduction_loop, threads)
    with mock_cuda_unavailable():
        return bound.to_code(config)


def _mask_sum(mask: torch.Tensor) -> torch.Tensor:
    out = torch.empty([mask.size(0)], dtype=torch.float32, device=mask.device)
    for tile_r in hl.tile(mask.size(0)):
        out[tile_r] = mask[tile_r, :].to(torch.float32).sum(-1)
    return out


@functools.cache
def _mask_sum_bound(n: int) -> BoundKernel:
    kernel = helion.kernel(_mask_sum, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        return cpu_bind(kernel, (torch.empty(_ROWS, n, dtype=torch.bool),))


@pytest.mark.parametrize(
    ("n", "vec_width", "reduction_loop", "threads", "packet"),
    [
        pytest.param(_N, 8, 1024, 64, "cutlass.Uint64", id="rolled-v8"),
        # A row that ends inside its last chunk masks that chunk: its byte
        # packets are predicated on the chunk, as an integer carrier's are.
        pytest.param(3000, 8, 1024, 64, "cutlass.Uint64", id="rolled-v8-ragged"),
        # 16 bytes is wider than one packed integer: scalar loads, as before.
        pytest.param(_N, 16, 1024, 64, None, id="rolled-v16"),
        # Lanes of one element: four per thread, which V8 does not divide,
        # or threads that cover the chunk.
        pytest.param(_N, 8, 1024, 256, None, id="rolled-v8-four-per-thread"),
        pytest.param(_N, 8, 64, 128, None, id="rolled-v8-covered-chunk"),
        # A persistent row (one 8-byte vector per thread) keeps its
        # per-element loads.
        pytest.param(512, 8, None, 64, None, id="persistent-v8"),
    ],
)
def test_bool_byte_packets_only_where_one_integer_holds_them(
    n: int,
    vec_width: int,
    reduction_loop: int | None,
    threads: int,
    packet: str | None,
) -> None:
    code = _mask_sum_code(n, vec_width, reduction_loop, threads)
    if reduction_loop is None:
        assert "roffset_" not in code, code
    packets, scalars = _loads(code, "mask")
    if packet is None:
        assert packets == 0 and scalars > 0, code
    else:
        assert packets == 1 and scalars == 0, code
        assert f"{packet})" in code, code


@pytest.mark.parametrize(
    ("n", "vec_width", "reduction_loop", "threads", "kept"),
    [
        pytest.param(_N, 8, 1024, 64, True, id="rolled-v8"),
        pytest.param(_N, 16, 1024, 64, False, id="rolled-v16"),
        pytest.param(_N, 1, 1024, 64, False, id="rolled-v1"),
        # V8 requested, but lanes of one element (as loaded above).
        pytest.param(_N, 8, 1024, 256, False, id="rolled-v8-four-per-thread"),
        pytest.param(_N, 8, 64, 128, False, id="rolled-v8-covered-chunk"),
        pytest.param(512, 8, None, 64, False, id="persistent-v8"),
    ],
)
def test_an_inert_bool_byte_packets_knob_turns_off(
    n: int, vec_width: int, reduction_loop: int | None, threads: int, kept: bool
) -> None:
    # Where no bool row rolls in lanes of a width one packed integer holds,
    # the knob changes no code, so normalization turns it off: the search
    # would otherwise compile and measure the same code twice.
    spec = _mask_sum_bound(n).config_spec
    config = spec.normalized_config(
        _mask_sum_config(spec, vec_width, reduction_loop, threads)
    )
    assert config.config["cute_bool_byte_packets"] is kept
    assert spec.normalized_config(config) == config


def test_bool_rows_load_as_byte_packets() -> None:
    # ``keep`` loads one 2-byte integer per lane at V2 in both sweeps, the
    # consume sweep's behind the barrier like ``grad``'s.
    reduce, consume = _sweeps(bool_byte_packets=True)
    for sweep in (reduce, consume):
        assert _loads(sweep, "keep") == (1, 0)
        assert "cutlass.Uint16)" in sweep
        assert "& 255) != cutlass.Uint8(0)" in sweep
    # Off by default: one byte load per element, in the V-loop.
    for sweep in _sweeps():
        assert _loads(sweep, "keep") == (0, 1)


def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(x.size(0)):
        out[tile_r] = x[tile_r, :].sum(-1)
    return out


def _mask_column_sum(mask: torch.Tensor) -> torch.Tensor:
    out = torch.empty([mask.size(1)], dtype=torch.float32, device=mask.device)
    for tile_n in hl.tile(mask.size(1)):
        out[tile_n] = mask[:, tile_n].to(torch.float32).sum(0)
    return out


def test_bool_byte_packets_are_offered_for_a_rollable_bool_row() -> None:
    # The knob opens on structure alone: the mask sum offers it at every
    # width (its search fingerprint does not change), a sum without a bool
    # row does not and rejects an explicit value.
    specs = [_mask_sum_bound(n).config_spec for n in (_N, 3000, 600)]
    assert all(spec.cute_bool_byte_packet_blocks for spec in specs)
    assert len({spec.structural_fingerprint() for spec in specs}) == 1
    # A column sum reads the bool rows across their stride-1 dim, which a
    # packet would walk: no knob.
    kernel = helion.kernel(_mask_column_sum, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        column = cpu_bind(kernel, (torch.empty(_N, 64, dtype=torch.bool),))
    assert column.config_spec.reduction_loops.valid_block_ids()
    assert not column.config_spec.cute_bool_byte_packet_blocks
    kernel = helion.kernel(_row_sum, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        spec = cpu_bind(kernel, (torch.empty(_ROWS, _N),)).config_spec
    assert not spec.cute_bool_byte_packet_blocks
    with pytest.raises(exc.InvalidConfig, match="cute_bool_byte_packets requires"):
        spec.normalized_config(helion.Config(cute_bool_byte_packets=True))
    # An explicit False, as a config tuned where the knob applies carries it,
    # is dropped.
    off = spec.normalized_config(
        helion.Config(**spec.default_config().config, cute_bool_byte_packets=False)
    )
    assert off == spec.default_config()


def test_a_pinned_reduction_slot_offers_no_bool_byte_packets() -> None:
    # A pinned slot's dim stays persistent (``ReductionLoopSpec.pinned``), so
    # the bool row it reads never rolls.
    kernel = helion.kernel(_mask_sum, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.empty(_ROWS, 2048, dtype=torch.bool),))
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    (slot,) = spec.reduction_loops
    # The fact is taken inside the compile, with the kernel's environment
    # and host function current.
    with bound.env, bound.host_function:
        offered = bool_reduction_row_blocks(bound.env, device_ir, spec)
    assert offered == {slot.block_id}
    spec.reduction_loops[0] = ReductionLoopSpec(
        block_id=slot.block_id,
        size_hint=slot.size_hint,
        persistent_reason="rolled by older versions",
    )
    with bound.env, bound.host_function:
        assert not bool_reduction_row_blocks(bound.env, device_ir, spec)


def test_bool_byte_packets_are_covered_on_rolled_seeds() -> None:
    # Off by default, the knob is offered to the search through a coverage
    # group: up to four of the first compiler seeds that roll the row at a
    # width one packed integer holds, each with the knob on.
    spec = _bound(scaled_workspace_reload).config_spec
    (group,) = (
        group
        for group in spec.compiler_coverage_groups
        if group.key == "cute_bool_byte_packets"
    )
    assert group.legacy is False and group.domain == (False, True)
    assert 1 <= len(group.witnesses) <= 4
    (rdim,) = spec.reduction_loops.valid_block_ids()
    for witness in group.witnesses:
        assert witness.value is True
        assert (
            spec.reduction_loops.config_get(
                list(witness.carrier.config["reduction_loops"]), rdim, None
            )
            is not None
        )
