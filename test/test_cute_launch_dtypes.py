"""A launch's tensors are compared with the element types its kernel names.

A raw launch takes new tensors without a rebind.  The MMA of a kernel, its
staged tiles and the boxes of its TensorMaps are of the element types the
kernel was compiled for, as are the copies of the raw warp TF32 kernel,
whatever the tensors of a launch hold, so the launcher compares the tensors
of every launch that it marshals with the types that the kernel names: in
its launch plans, or, where a native module has no plan for a tensor (the
raw warp TF32 kernel's four, the flat grouped template's bias), in the
module itself (``launcher._validate_compiled_dtypes``).  The tests call that
comparison on stand-ins for a compiled kernel, and marshal the launches of
kernels that are bound and rendered on a CPU: two grouped worklists, a dense
GEMM, one with an auxiliary input, the flat grouped template, the raw warp
TF32 kernel, twelve forward attention bodies and three backward ones.  The
last two tests pin what the comparison does not reach (``KNOWN_GAPS.md``,
cute-launch-takes-another-element-type): an output that a tcgen05 GEMM
stores without a descriptor, and the query and output of a paged attention
kernel, are marshalled in another element type.  Nothing is launched.
"""

from __future__ import annotations

import ast
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.tcgen05_flat_grouped_config import K_KEY
from helion._compiler.cute.tcgen05_flat_grouped_config import WARPS_KEY
from helion._compiler.cute.tcgen05_tma_rn import CONVERSION_KEY
from helion._compiler.cute.tcgen05_tma_rn import WARP_RAW
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing.cute_aux import aux_config
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_flash_kernels import dot_attention_rows
from helion._testing.cute_flat_grouped import cuda_binding
from helion._testing.cute_grouped_gemm import _grouped_offsets_k64
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion._testing.cute_paged_partition import partition_attention_args
from helion._testing.cute_paged_stream import stream_bound
from helion._testing.cute_paged_stream import stream_config
from helion._testing.cute_paged_stream import stream_render
from helion.exc import BackendUnsupported
import helion.language as hl
import helion.runtime.cute.launcher as launcher
from helion.runtime.kernel import Kernel

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    # A launch as a host function issues it: the device kernel, its
    # arguments and the grid.
    _Launch = tuple[Any, tuple[Any, ...], tuple[int, ...]]

pytestmark = pytest.mark.cpu_only

_REFUSAL = "a kernel launches on tensors of the element types it was compiled for"
# The block masks here are built on a CPU on purpose: nothing is launched.
_CPU = torch.device("cpu")


def _kernel(*plans: dict[str, object]) -> SimpleNamespace:
    """A stand-in for a compiled kernel: its launch plans."""
    return SimpleNamespace(_helion_cute_wrapper_plans=list(plans))


def _operands(dtype: str) -> dict[str, object]:
    return {"kind": "tcgen05_ab_tma", "lhs_idx": 0, "rhs_idx": 1, "input_dtype": dtype}


_STORE: dict[str, object] = {
    "kind": "tcgen05_d_tma",
    "d_idx": 2,
    "output_dtype": "cutlass.BFloat16",
}


@pytest.mark.parametrize(
    ("compiled", "launched"),
    [
        ("cutlass.BFloat16", torch.float16),
        ("cutlass.Float16", torch.bfloat16),
    ],
)
def test_half_precision_operands_of_the_other_type_are_refused(
    compiled: str, launched: torch.dtype
) -> None:
    # FP16 and BF16 operands agree with each other and have one size: only
    # the compiled type tells them apart.
    check = launcher._validate_compiled_dtypes
    kernel = _kernel(_operands(compiled), _STORE)
    other = torch.float16 if launched is torch.bfloat16 else torch.bfloat16
    bound = torch.zeros(1, dtype=other)
    output = torch.zeros(1, dtype=torch.bfloat16)
    check(kernel, (bound, bound, output))
    wrong = torch.zeros(1, dtype=launched)
    for args in (
        (wrong, wrong, output),
        (wrong, bound, output),
        (bound, wrong, output),
    ):
        with pytest.raises(BackendUnsupported, match=_REFUSAL):
            check(kernel, args)


def test_every_argument_that_a_plan_names_is_compared() -> None:
    """The comparison reads the kernel's own plans, each for the arguments
    it names: an operand plan its two operands and the type the MMA reads
    them in (FP32 ones under the name TFloat32), an output descriptor its
    output and the type it is stored in, the TensorMap of an auxiliary input
    that input and the type it is loaded in, a forward attention plan of
    five kinds its query, keys, values and output and the type of the four
    (and where the kernel has them a bias of that type, an FP32 log-sum-exp,
    row maxima and slopes, and the inputs of a row epilogue with their own
    types), a backward attention plan six tensors in its type and three in
    FP32. A second product's operand plan and a descriptor of a second
    output are compared like the first. An argument that two plans name in
    two types takes a tensor of either and no other. A position that holds
    no tensor or lies outside the arguments is left alone, as is a plan of
    another kind. The refusal names the argument, its type and the compiled
    one."""
    check = launcher._validate_compiled_dtypes
    fp32 = torch.zeros(1)
    bf16 = torch.zeros(1, dtype=torch.bfloat16)
    fp16 = torch.zeros(1, dtype=torch.float16)
    operands = _operands("cutlass.TFloat32")
    check(_kernel(operands, _STORE), (fp32, fp32, bf16))
    for other, named in (
        ((bf16, fp32, bf16), "argument 0 is cutlass.BFloat16, and the kernel"),
        ((fp32, bf16, bf16), "argument 1 is cutlass.BFloat16, and the kernel"),
        ((fp32, fp32, fp32), "argument 2 is cutlass.Float32, and the kernel"),
    ):
        with pytest.raises(BackendUnsupported, match=_REFUSAL) as refused:
            check(_kernel(operands, _STORE), other)
        assert named in str(refused.value)
    assert str(refused.value).endswith("was compiled for cutlass.BFloat16")

    # A second product over two more arguments, and one that shares the
    # first product's A: every operand is held to its plan's type.
    second = {**_operands("cutlass.BFloat16"), "lhs_idx": 3, "rhs_idx": 4}
    kernel = _kernel(operands, second, _STORE)
    check(kernel, (fp32, fp32, bf16, bf16, bf16))
    for wrong in (3, 4):
        launch = [fp32, fp32, bf16, bf16, bf16]
        launch[wrong] = fp16
        with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
            check(kernel, tuple(launch))
    with pytest.raises(BackendUnsupported, match="argument 0 is"):
        check(kernel, (bf16, fp32, bf16, bf16, bf16))
    shared = {**operands, "rhs_idx": 3}
    check(_kernel(operands, shared, _STORE), (fp32, fp32, bf16, fp32))
    with pytest.raises(BackendUnsupported, match="argument 3 is"):
        check(_kernel(operands, shared, _STORE), (fp32, fp32, bf16, bf16))

    # Descriptors of two outputs, each in its type, and two descriptors of
    # one output (a static layout with a tail).
    wide = {**_STORE, "d_idx": 3, "output_dtype": "cutlass.Float32"}
    kernel = _kernel(operands, _STORE, wide)
    check(kernel, (fp32, fp32, bf16, fp32))
    with pytest.raises(BackendUnsupported, match="argument 2 is"):
        check(kernel, (fp32, fp32, fp16, fp32))
    with pytest.raises(BackendUnsupported, match="argument 3 is"):
        check(kernel, (fp32, fp32, bf16, bf16))
    kernel = _kernel(operands, _STORE, dict(_STORE))
    check(kernel, (fp32, fp32, bf16))
    with pytest.raises(BackendUnsupported, match="argument 2 is"):
        check(kernel, (fp32, fp32, fp16))

    # An auxiliary input's TensorMap names that input and its type.
    aux = {"kind": "tcgen05_aux_tma", "c_idx": 3, "input_dtype": "cutlass.BFloat16"}
    kernel = _kernel(operands, _STORE, aux)
    check(kernel, (fp32, fp32, bf16, bf16))
    with pytest.raises(BackendUnsupported, match="argument 3 is cutlass.Float16"):
        check(kernel, (fp32, fp32, bf16, fp16))

    # The two kinds of the flat grouped template name their operands as an
    # operand plan does.
    for kind in ("tcgen05_grouped_rna", "tcgen05_grouped_tma_rn"):
        flat = {**operands, "kind": kind, "lhs_idx": 2, "rhs_idx": 1}
        store = {**_STORE, "d_idx": 4, "output_dtype": "cutlass.Float32"}
        kernel = _kernel(flat, store)
        check(kernel, (4, fp32, fp32, fp16, fp32))
        for wrong in (1, 2, 4):
            launch = [4, fp32, fp32, fp16, fp32]
            launch[wrong] = fp16
            with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
                check(kernel, tuple(launch))

    # A forward attention plan names its query, keys, values and output and
    # the one type of the four: the fused forward body's, the row program's,
    # the small biased body's, the gated body's and the gated row program's.
    for kind in (
        "helion_flash",
        "helion_flash_row_mma",
        "helion_small_biased_attention",
        "helion_flash_gated",
        "helion_flash_gated_row_mma",
    ):
        attention: dict[str, object] = {
            "kind": kind,
            "q_idx": 2,
            "k_idx": 3,
            "v_idx": 4,
            "o_idx": 5,
            "dtype": "cutlass.BFloat16",
        }
        kernel = _kernel(attention)
        check(kernel, (8, 0.5, bf16, bf16, bf16, bf16, fp32))
        for wrong in (2, 3, 4, 5):
            launch = [8, 0.5, bf16, bf16, bf16, bf16, fp32]
            launch[wrong] = fp16
            with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
                check(kernel, tuple(launch))
    # A forward plan also names, where the kernel has them, a bias of the
    # plan's type, an FP32 log-sum-exp, row maxima and slopes, and the inputs
    # of its row epilogue, each with a type of its own: the fused forward
    # body has all of them, the row program a bias, a log-sum-exp and the
    # inputs, the small biased body a bias.
    fused: dict[str, object] = {
        "kind": "helion_flash",
        "q_idx": 0,
        "k_idx": 1,
        "v_idx": 2,
        "o_idx": 3,
        "bias_idx": 4,
        "lse_idx": 5,
        "row_max_idx": 6,
        "alibi_idx": 7,
        "epi_aux_count": 2,
        "epi_aux0_idx": 8,
        "epi_aux0_dtype": "cutlass.BFloat16",
        "epi_aux1_idx": 9,
        "epi_aux1_dtype": "cutlass.Float32",
        "dtype": "cutlass.BFloat16",
    }
    as_bound = [bf16, bf16, bf16, bf16, bf16, fp32, fp32, fp32, bf16, fp32]
    for kind in ("helion_flash", "helion_flash_row_mma"):
        every = {**fused, "kind": kind}
        check(_kernel(every), tuple(as_bound))
        for wrong, tensor in enumerate(as_bound):
            launch = list(as_bound)
            launch[wrong] = fp16 if tensor is bf16 else bf16
            with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
                check(_kernel(every), tuple(launch))
    small = {
        "kind": "helion_small_biased_attention",
        "dtype": "cutlass.BFloat16",
        **{key: at for at, key in enumerate(("q_idx", "k_idx", "v_idx", "o_idx"))},
        "bias_idx": 4,
    }
    check(_kernel(small), (bf16, bf16, bf16, bf16, bf16))
    with pytest.raises(BackendUnsupported, match="argument 4 is cutlass.Float16"):
        check(_kernel(small), (bf16, bf16, bf16, bf16, fp16))
    # A plan that counts one input, or names no type for the second (a
    # program generated before the plans named it), leaves the second alone.
    check(_kernel({**fused, "epi_aux_count": 1}), (*as_bound[:9], bf16))
    older = {key: value for key, value in fused.items() if key != "epi_aux1_dtype"}
    check(_kernel(older), (*as_bound[:9], bf16))
    # A row program's plan that names the four and no type (a program
    # generated before the plan named it) leaves its launch alone.
    rows = {"kind": "helion_flash_row_mma", "q_idx": 0, "k_idx": 1, "v_idx": 2}
    check(_kernel({**rows, "o_idx": 3}), (fp16, bf16, fp32, fp16))

    # A backward attention plan, of the fused kernels or of the row program,
    # names nine tensors: six in its one type, and the log-sum-exp, delta and
    # the gradient of the query, which are FP32 for every kernel of the kind.
    roles = ("q", "k", "v", "do", "lse", "delta", "dq", "dk", "dv")
    for kind in ("helion_flash_bwd", "helion_flash_bwd_row_mma"):
        backward: dict[str, object] = {"kind": kind, "dtype": "cutlass.BFloat16"}
        backward.update({f"{role}_idx": at for at, role in enumerate(roles)})
        kernel = _kernel(backward)
        as_bound = [bf16, bf16, bf16, bf16, fp32, fp32, fp32, bf16, bf16]
        check(kernel, tuple(as_bound))
        for wrong, role in enumerate(roles):
            launch = list(as_bound)
            launch[wrong] = bf16 if role in ("lse", "delta", "dq") else fp16
            with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
                check(kernel, tuple(launch))

    # Two plans that name one argument in two types take a tensor of either
    # type and no other; the refusal names both.
    kernel = _kernel(operands, {**_STORE, "d_idx": 0})
    for first in (fp32, bf16):
        check(kernel, (first, fp32))
    with pytest.raises(BackendUnsupported, match="argument 0 is") as refused:
        check(kernel, (fp16, fp32))
    assert str(refused.value).endswith(
        "was compiled for cutlass.BFloat16 or cutlass.Float32"
    )
    with pytest.raises(BackendUnsupported, match="argument 1 is"):
        check(kernel, (fp32, bf16))

    # A position that holds no tensor or lies outside the arguments, a plan
    # that names no type, a plan of another kind, and a kernel without plans.
    check(_kernel(operands, _STORE), (4, fp32, bf16))
    for nowhere in (3, -1):
        check(_kernel({**operands, "rhs_idx": nowhere}, _STORE), (fp32, bf16, bf16))
    untyped = {"kind": "tcgen05_ab_tma", "lhs_idx": 0, "rhs_idx": 1}
    check(_kernel(untyped, _STORE), (bf16, fp32, bf16))
    check(_kernel({**operands, "kind": "gathered_mma_tma"}), (bf16, bf16))
    check(_kernel(), (bf16, fp32, fp32))


def test_a_module_without_plans_names_the_types_of_its_tensors_itself() -> None:
    """A native module states the element type of a tensor that no plan of
    its names, by the launch's argument, and a launch is held to it as to a
    plan's: a module without plans all its tensors, and one with plans the
    tensor that they leave out. The types are read once for a kernel, with
    its plans. A kernel that names nothing is compared with nothing."""
    check = launcher._validate_compiled_dtypes
    fp32 = torch.zeros(1)
    fp16 = torch.zeros(1, dtype=torch.float16)
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=[],
        _helion_cute_compiled_dtypes={1: "cutlass.Float32", 2: "cutlass.Float32"},
    )
    check(kernel, (fp16, fp32, fp32))
    for wrong in (1, 2):
        launch = [fp16, fp32, fp32]
        launch[wrong] = fp16
        with pytest.raises(BackendUnsupported, match=_REFUSAL) as refused:
            check(kernel, tuple(launch))
        assert f"argument {wrong} is cutlass.Float16" in str(refused.value)
    # Plans for two operands and an output, and a statement for a fourth
    # tensor: the launch is held to all four.
    kernel = _kernel(_operands("cutlass.TFloat32"), {**_STORE, "d_idx": 3})
    kernel._helion_cute_compiled_dtypes = {2: "cutlass.Float32"}
    bf16 = torch.zeros(1, dtype=torch.bfloat16)
    check(kernel, (fp32, fp32, fp32, bf16))
    for wrong in range(4):
        launch = [fp32, fp32, fp32, bf16]
        launch[wrong] = fp16
        with pytest.raises(BackendUnsupported, match=f"argument {wrong} is"):
            check(kernel, tuple(launch))
    # The kernel's descriptor holds the types, and is built once for its
    # list of plans: a statement that changes afterwards is not read again.
    table = launcher.cute_launch_descriptor(kernel).compiled_dtypes
    assert dict(table) == {
        0: ("cutlass.Float32",),
        1: ("cutlass.Float32",),
        3: ("cutlass.BFloat16",),
        2: ("cutlass.Float32",),
    }
    kernel._helion_cute_compiled_dtypes = {}
    assert launcher.cute_launch_descriptor(kernel).compiled_dtypes is table
    check(_kernel(), (fp16, fp16, fp16))


def _marshalling_on_a_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The launcher's marshalling with host pointers for device ones, its
    device checks replaced, and a grouped plan's arguments taken as given."""
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_static_layout_arg",
        lambda plan, args: args[plan["layout_idx"]],
    )
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_dynamic_ab_tensor_arg",
        lambda plan, args, key, operand: args[plan[key]],
    )


def _issued_launch(
    kernel: helion.Kernel[Any],
    config: helion.Config | None,
    args: tuple[Any, ...],
    tmp_path: Path,
    over: dict[str, object] | None = None,
) -> _Launch:
    """Bind ``kernel`` on ``args``, render ``config`` (``None``: the bind's
    default config, with the knobs of ``over`` over it), and take the launch
    that the rendered host function issues for those arguments."""
    with tcgen05_target():
        bound = kernel.bind(args)
        if config is None:
            config = bound.config_spec.default_config()
            if over is not None:
                config = helion.Config.from_dict(config.config | over)
        source = bound.to_code(config)
    return _launch_of(source, kernel.fn.__name__, args, tmp_path)


def _launch_of(
    source: str, name: str, args: tuple[Any, ...], tmp_path: Path
) -> _Launch:
    """The launch that the host function ``name`` of the rendered ``source``
    issues for ``args``."""
    launches: list[_Launch] = []

    def record(device_kernel: Any, grid: Any, *launched: Any, **_: object) -> None:
        launches.append((device_kernel, launched, (*grid, *(1,) * (3 - len(grid)))))

    path = tmp_path / "bound.py"
    path.write_text(source)
    host = getattr(load_generated_module(path), name)
    with tcgen05_target():
        host(*args, _launcher=record)
    (launch,) = launches
    return launch


def _plans(device_kernel: Any, kind: str) -> list[dict[str, Any]]:
    plans = device_kernel._helion_cute_wrapper_plans
    return [plan for plan in plans if plan["kind"] == kind]


def _refused_with(
    launch: _Launch, positions: tuple[int, ...], dtype: torch.dtype
) -> None:
    """The launch with tensors of ``dtype``, of the same sizes, at
    ``positions`` is refused where it is marshalled, for one of them."""
    device_kernel, as_bound, grid = launch
    other = list(as_bound)
    for position in positions:
        assert as_bound[position].dtype != dtype
        other[position] = torch.empty_like(as_bound[position], dtype=dtype)
    with pytest.raises(BackendUnsupported, match=_REFUSAL) as refused:
        launcher._build_cute_schema_and_args(device_kernel, tuple(other), grid)
    text = str(refused.value)
    assert any(f"argument {position} is " in text for position in positions)


# Two worklists under device offsets: one whose output descriptor the device
# builds, and one under the bounded output shift. Each is its kernel's
# function, its config and its operands' sizes: rows, N, K and the groups'
# offsets.
_WORKLISTS: dict[
    str,
    tuple[Callable[..., Any], Callable[[], helion.Config], int, int, int, list[int]],
] = {
    "device offsets": (
        _device_offsets_kernel.fn,
        lambda: _selected_config(64),
        1024,
        256,
        128,
        [128 * group for group in range(9)],
    ),
    "bounded output shift": (
        _grouped_offsets_k64.fn,
        lambda: grouped_d_shift_config("nm"),
        640,
        512,
        256,
        [0, 0, 1, 129, 257, 385, 513, 639, 640],
    ),
}


def _worklist_operands(route: str, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    _, _, rows, n, k, offsets = _WORKLISTS[route]
    return (
        torch.empty(rows, k, dtype=dtype),
        torch.empty(len(offsets) - 1, n, k, dtype=dtype),
        torch.tensor(offsets, dtype=torch.int32),
    )


@pytest.mark.cpu_render()
@pytest.mark.parametrize("route", list(_WORKLISTS))
def test_a_bf16_worklist_refuses_fp16_tensors_where_its_launch_is_marshalled(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worklist is bound on BF16 operands and rendered, and its host
    function issues the launch of those operands, which the comparison
    takes. The same launch on FP16 operands of the same sizes, on an FP16 A
    or FP16 weights alone, or into an FP16 output, is refused where the
    launch is marshalled. Under the bounded output shift, the one worklist
    whose marshalling ends on a CPU, the launch of the bind's own operands
    is marshalled as well."""
    function, make_config, *_ = _WORKLISTS[route]
    # A worklist's row indices are spelled in its offsets' type, int32: the
    # kernel names it, whatever HELION_INDEX_DTYPE says.
    kernel = helion.kernel(
        function,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    _marshalling_on_a_cpu(monkeypatch)
    launch = _issued_launch(
        kernel, make_config(), _worklist_operands(route, torch.bfloat16), tmp_path
    )
    device_kernel, as_bound, grid = launch
    (grouped,) = _plans(device_kernel, "tcgen05_grouped_static_persistent")
    shifted = route == "bounded output shift"
    assert bool(grouped.get("bounded_output_shift")) is shifted
    # The kernel's plans name one pair of operands and one output, in BF16.
    (ab,) = _plans(device_kernel, "tcgen05_ab_tma")
    assert ab["input_dtype"] == "cutlass.BFloat16"
    stores = _plans(device_kernel, "tcgen05_d_tma")
    assert {plan["output_dtype"] for plan in stores} == {"cutlass.BFloat16"}
    (d_idx,) = {plan["d_idx"] for plan in stores}
    launcher._validate_compiled_dtypes(device_kernel, as_bound)
    if shifted:
        launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    _refused_with(launch, (ab["lhs_idx"], ab["rhs_idx"]), torch.float16)
    for position in (ab["lhs_idx"], ab["rhs_idx"], d_idx):
        _refused_with(launch, (position,), torch.float16)


# A dense GEMM's role-local kernel with operands and output through TensorMaps.
_DENSE_CONFIG: dict[str, object] = {
    "block_sizes": [128, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_strategy": "role_local_monolithic",
    "tcgen05_persistence_model": "static_persistent",
}


@pytest.mark.cpu_render()
def test_a_dense_bf16_launch_refuses_fp16_tensors_where_it_is_marshalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dense GEMM has no grouped plan: its operand plan and its output
    descriptor name the three tensors. The launch of the bind's own BF16
    tensors is marshalled; FP16 operands of the same sizes, either of them
    alone, or an FP16 output are refused where the launch is marshalled."""
    _marshalling_on_a_cpu(monkeypatch)
    args = (
        torch.empty(512, 256, dtype=torch.bfloat16),
        torch.empty(256, 512, dtype=torch.bfloat16),
        torch.empty(512, 512, dtype=torch.bfloat16),
    )
    launch = _issued_launch(
        plain_mm_into, helion.Config.from_dict(_DENSE_CONFIG), args, tmp_path
    )
    device_kernel, as_bound, grid = launch
    assert not _plans(device_kernel, "tcgen05_grouped_static_persistent")
    (ab,) = _plans(device_kernel, "tcgen05_ab_tma")
    (store,) = _plans(device_kernel, "tcgen05_d_tma")
    assert (ab["input_dtype"], store["output_dtype"]) == (
        "cutlass.BFloat16",
        "cutlass.BFloat16",
    )
    assert {ab["lhs_idx"], ab["rhs_idx"], store["d_idx"]} == {0, 1, 2}
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    _refused_with(launch, (ab["lhs_idx"], ab["rhs_idx"]), torch.float16)
    _refused_with(launch, (ab["lhs_idx"],), torch.float16)
    _refused_with(launch, (ab["rhs_idx"],), torch.float16)
    _refused_with(launch, (store["d_idx"],), torch.float16)
    _refused_with(launch, (store["d_idx"],), torch.float32)


@pytest.mark.cpu_render()
def test_an_auxiliary_input_through_a_tensormap_is_held_to_its_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An auxiliary input that the epilogue loads through a TensorMap of its
    own: the map's plan names the input and the type it is loaded in, and an
    FP16 tensor in the place of the bind's BF16 one is refused where the
    launch is marshalled, as is one in the place of an operand or of the
    output, which the kernel's other plans name."""
    _marshalling_on_a_cpu(monkeypatch)
    args = (
        torch.empty(256, 128, dtype=torch.bfloat16),
        torch.empty(128, 512, dtype=torch.bfloat16),
        torch.empty(256, 512, dtype=torch.bfloat16),
    )
    launch = _issued_launch(
        rank_two_aux, aux_config(block_sizes=[128, 128, 64]), args, tmp_path
    )
    device_kernel, as_bound, grid = launch
    (aux,) = _plans(device_kernel, "tcgen05_aux_tma")
    assert aux["input_dtype"] == "cutlass.BFloat16"
    assert as_bound[aux["c_idx"]] is args[2]
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    (ab,) = _plans(device_kernel, "tcgen05_ab_tma")
    stores = _plans(device_kernel, "tcgen05_d_tma")
    named = {aux["c_idx"], ab["lhs_idx"], ab["rhs_idx"]}
    named |= {plan["d_idx"] for plan in stores}
    assert len(named) == 4
    for position in sorted(named):
        _refused_with(launch, (position,), torch.float16)


def _native_grouped_launch(selection: dict[str, object]) -> _Launch:
    """The example's jagged kernel bound for a device that the process does
    not have, with ``selection`` over its default config: the launch that its
    compiled host function issues for the bind's own tensors."""
    with cuda_binding(static=True, original=True, k=128, n=128) as bound:
        spec = bound.config_spec
        config = spec.normalized_config(
            helion.Config.from_dict(spec._base_default_config().config | selection)
        )
        # The tensors that the binding was made on.
        arguments = tuple(
            bound._runtime_tensor_refs_by_name[name]()
            for name in bound.kernel.signature.parameters
        )
        with bound.env.suspend():
            source = bound.to_code(config)
            compiled = bound.compile_config(config, allow_print=False)
            (device_kernel,) = CuteBackend._compiled_kernels(
                compiled, bound.kernel.name
            )
            (device_count,) = (
                alias.asname
                for node in ast.parse(source).body
                if isinstance(node, ast.ImportFrom) and node.module == "helion.runtime"
                for alias in node.names
                if alias.name == "get_num_sm" and alias.asname is not None
            )
            launches: list[_Launch] = []

            def record(kernel: Any, grid: Any, *launched: Any, **_: object) -> None:
                launches.append((kernel, launched, (*grid, *(1,) * (3 - len(grid)))))

            with (
                torch.no_grad(),
                patch.dict(compiled.__globals__, {device_count: lambda device: 148}),
            ):
                compiled(*arguments, _launcher=record)
    (launch,) = launches
    assert launch[0] is device_kernel
    return launch


def test_the_flat_grouped_template_is_held_to_its_fp32_operands_and_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flat grouped template's plans are of kinds of their own and name
    its two FP32 operands and its FP32 output, and its module states the
    type of the bias, which no plan names. The launch that its compiled
    host function issues is marshalled, and an FP16 tensor of the same shape
    in the place of an operand, of the bias or of the output is refused."""
    _marshalling_on_a_cpu(monkeypatch)
    launch = _native_grouped_launch({WARPS_KEY: 4, K_KEY: 32})
    device_kernel, as_bound, _grid = launch
    (flat,) = _plans(device_kernel, "tcgen05_grouped_rna")
    (store,) = _plans(device_kernel, "tcgen05_d_tma")
    assert (flat["input_dtype"], store["output_dtype"]) == (
        "cutlass.TFloat32",
        "cutlass.Float32",
    )
    assert not _plans(device_kernel, "tcgen05_grouped_static_persistent")
    stated = device_kernel._helion_cute_compiled_dtypes
    assert stated == {3: "cutlass.Float32"}
    named = {flat["lhs_idx"], flat["rhs_idx"], store["d_idx"], *stated}
    # The four floating-point tensors of the launch, and no other argument.
    assert named == {
        position
        for position, value in enumerate(as_bound)
        if isinstance(value, torch.Tensor) and value.is_floating_point()
    }
    launcher._build_cute_schema_and_args(*launch)
    for position in sorted(named):
        _refused_with(launch, (position,), torch.float16)


def test_the_raw_warp_tf32_kernel_is_held_to_its_fp32_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The raw warp TF32 kernel is a native module without wrapper plans: it
    states the element type of its four tensors itself. The launch that its
    compiled host function issues is marshalled, and an FP16 tensor of the
    same shape in the place of A, of the weights, of the bias or of the
    output is refused."""
    _marshalling_on_a_cpu(monkeypatch)
    launch = _native_grouped_launch({CONVERSION_KEY: WARP_RAW})
    device_kernel, as_bound, _grid = launch
    assert device_kernel._helion_cute_wrapper_plans == []
    stated = device_kernel._helion_cute_compiled_dtypes
    assert stated == dict.fromkeys(range(1, 5), "cutlass.Float32")
    assert all(as_bound[position].dtype == torch.float32 for position in stated)
    launcher._build_cute_schema_and_args(*launch)
    for position in stated:
        _refused_with(launch, (position,), torch.float16)


def _gated_attention() -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """The gated attention example's kernel, as a kernel object of this
    module, and BF16 arguments for it."""
    example = import_path(EXAMPLES_DIR / "jagged_hstu_attn.py")
    kernel = helion.kernel(example._helion_jagged_attention_kernel.fn, fast_math=True)
    rows = torch.empty((3044, 8, 64), dtype=torch.bfloat16)
    args = (
        512,
        1.0 / 64**2,
        rows,
        torch.empty_like(rows),
        torch.empty_like(rows),
        torch.zeros(9, dtype=torch.int64),
    )
    return kernel, args


def _causal(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> torch.Tensor:
    return q_idx >= kv_idx


def _score(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> torch.Tensor:
    return score


def _biased_attention(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Dense attention with a tensor bias on the scores."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    bias_view = bias.reshape([-1, m_dim, n_dim])
    out = torch.empty_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = qk + bias_view[tile_b, tile_m, tile_n]
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


def _alibi_attention(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, slopes: torch.Tensor
) -> torch.Tensor:
    """Dense causal attention with ALiBi slopes, one a head."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            q_idx = tile_m.index[None, :, None]
            kv_idx = tile_n.index[None, None, :]
            qk = qk + (kv_idx - q_idx) * slopes[tile_b.index % heads]
            qk = torch.where(q_idx >= kv_idx, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


def _row_gated_attention(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, g_in: torch.Tensor
) -> torch.Tensor:
    """Dense attention whose row epilogue multiplies the output by a
    separate gate of the output's sizes."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    g_view = g_in.reshape([-1, m_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        o = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = (o * g_view[tile_b, tile_m, :]).to(out.dtype)
    return out.view(q_in.size())


def _dense_attention(
    extra: str, seq: int = 1024
) -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """A dense attention kernel of this module with one more input: a tensor
    bias (``bias``), ALiBi slopes (``slopes``) or the gate of a row epilogue
    (``rows``, ``fp32 rows``). Its arguments are BF16 tensors of ``seq`` rows;
    the bias is BF16, the slopes are FP32, and the gate is BF16 or FP32."""
    q, k, v = (torch.empty(1, 4, seq, 64, dtype=torch.bfloat16) for _ in range(3))
    if extra == "bias":
        function = _biased_attention
        last = torch.empty(1, 4, seq, seq, dtype=torch.bfloat16)
    elif extra == "slopes":
        function = _alibi_attention
        last = torch.zeros(4)
    else:
        function = _row_gated_attention
        gate = torch.float32 if extra == "fp32 rows" else torch.bfloat16
        last = torch.empty(1, 4, seq, 64, dtype=gate)
    kernel = helion.kernel(function, backend="cute", static_shapes=True)
    return kernel, (q, k, v, last)


def _attention_with_lse() -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """The attention example's forward kernel, as a kernel object of this
    module, and BF16 arguments for it. The kernel returns its output and an
    FP32 log-sum-exp."""
    example = import_path(EXAMPLES_DIR / "attention.py")
    kernel = helion.kernel(
        example.attention.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = tuple(torch.empty(1, 4, 256, 64, dtype=torch.bfloat16) for _ in range(3))
    return kernel, args


def _flex_attention() -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """The flex attention example's forward kernel, as a kernel object of
    this module, and BF16 arguments for it under a causal mask. The kernel
    returns its output and an FP32 log-sum-exp."""
    example = import_path(EXAMPLES_DIR / "flex_attention.py")
    shipped = example.helion_flex_attention_kernel
    kernel = Kernel(shipped.fn, settings=shipped.settings.copy(backend="cute"))
    q, k, v = (torch.empty(1, 4, 256, 64, dtype=torch.bfloat16) for _ in range(3))
    mask = create_block_mask(_causal, None, None, 256, 256, device=_CPU, BLOCK_SIZE=128)
    args = (
        q,
        k,
        v,
        _score,
        mask.kv_num_blocks,
        mask.kv_indices,
        mask.full_kv_num_blocks,
        mask.full_kv_indices,
        mask.mask_mod,
        mask.BLOCK_SIZE[0],
        mask.BLOCK_SIZE[1],
        0.125,
        False,
    )
    return kernel, args


# The config that selects the row program of a dense attention kernel.
_ROW_PROGRAM: dict[str, object] = {
    "block_sizes": [1, 128, 128],
    "cute_flash_pipeline_family": "row_mma",
}

# The forward attention bodies whose plans name their tensors and one type:
# the plan's kind and the config that selects the body (the bind's default
# config for the fused forward ones and for the small biased body, which a
# biased kernel of 128 rows gets). Nine of the kernels have one more tensor
# that the plan names. Of the fused forward body: the flex attention
# example's log-sum-exp output, and dense kernels' bias, ALiBi slopes and the
# gate of a row epilogue; the gate is bound twice, in FP32 under the bind's
# default config, and in BF16 under the staged output (the default config
# with that one knob), where the kernel stages the gate through a TensorMap.
# Of the small biased body, its bias. Of the row program: the attention
# example's log-sum-exp output, a dense kernel's bias, and an FP32 gate.
_ATTENTION: dict[str, tuple[str, dict[str, object] | None]] = {
    "forward": ("helion_flash", None),
    "forward with a log-sum-exp": ("helion_flash", None),
    "forward with a bias": ("helion_flash", None),
    "forward with slopes": ("helion_flash", None),
    "forward with a row input": ("helion_flash", None),
    "forward with a staged row input": ("helion_flash", None),
    "small biased": ("helion_small_biased_attention", None),
    "row program with a log-sum-exp": ("helion_flash_row_mma", _ROW_PROGRAM),
    "row program with a bias": ("helion_flash_row_mma", _ROW_PROGRAM),
    "row program with a row input": ("helion_flash_row_mma", _ROW_PROGRAM),
    "gated": (
        "helion_flash_gated",
        {
            "block_sizes": [128, 128],
            "cute_flash_kv_stage": 3,
            "cute_flash_gate_warpgroups": 2,
        },
    ),
    "gated row program": (
        "helion_flash_gated_row_mma",
        {
            "block_sizes": [32, 64],
            "cute_flash_kv_stage": 2,
            "cute_flash_gated_row_warps": 4,
        },
    ),
}


@pytest.mark.cpu_render()
@pytest.mark.parametrize("body", list(_ATTENTION))
def test_an_attention_launch_refuses_fp16_tensors_where_it_is_marshalled(
    body: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attention kernel of the fused forward body, of the small biased
    body, of the row program, of the gated body or of the gated row program
    is bound on BF16 tensors, and its plan names the query, the keys, the
    values and the output in BF16. The launch that its host function issues
    is marshalled, and an FP16 tensor of the same sizes in the place of any
    one of the four is refused where the launch is marshalled. Nine kernels
    have one more tensor that the plan names, and a tensor of another type
    in its place is refused: FP16 for a BF16 bias, BF16 for an FP32
    log-sum-exp output and for FP32 ALiBi slopes, and for the gate of a row
    epilogue, whose type the plan names (``epi_aux0_dtype``), BF16 where it
    is FP32 and FP16 where it is BF16 and staged through a TensorMap."""
    _marshalling_on_a_cpu(monkeypatch)
    kind, knobs = _ATTENTION[body]
    # The one more tensor of a body, as its plan names it, and the type that
    # is refused in its place.
    more = {
        "forward with a log-sum-exp": ("lse_idx", torch.bfloat16),
        "forward with a bias": ("bias_idx", torch.float16),
        "forward with slopes": ("alibi_idx", torch.bfloat16),
        "forward with a row input": ("epi_aux0_idx", torch.bfloat16),
        "forward with a staged row input": ("epi_aux0_idx", torch.float16),
        "small biased": ("bias_idx", torch.float16),
        "row program with a log-sum-exp": ("lse_idx", torch.bfloat16),
        "row program with a bias": ("bias_idx", torch.float16),
        "row program with a row input": ("epi_aux0_idx", torch.bfloat16),
    }.get(body)
    # The type that the plan names for a row epilogue's gate.
    gate = {
        "forward with a row input": "cutlass.Float32",
        "forward with a staged row input": "cutlass.BFloat16",
        "row program with a row input": "cutlass.Float32",
    }.get(body)
    staged = body == "forward with a staged row input"
    if body == "forward":
        kernel = helion.kernel(
            dot_attention_rows.fn, backend="cute", static_shapes=True
        )
        args: tuple[Any, ...] = tuple(
            torch.empty(4, 256, 64, dtype=torch.bfloat16) for _ in range(3)
        )
    elif body == "forward with a log-sum-exp":
        kernel, args = _flex_attention()
    elif body == "forward with a bias":
        kernel, args = _dense_attention("bias")
    elif body == "forward with slopes":
        kernel, args = _dense_attention("slopes")
    elif body == "small biased":
        kernel, args = _dense_attention("bias", seq=128)
    elif body == "row program with a log-sum-exp":
        kernel, args = _attention_with_lse()
    elif body == "row program with a bias":
        kernel, args = _dense_attention("bias", seq=256)
    elif body == "row program with a row input":
        kernel, args = _dense_attention("fp32 rows", seq=256)
    elif gate:
        kernel, args = _dense_attention("rows" if staged else "fp32 rows")
    else:
        kernel, args = _gated_attention()
    config = None if knobs is None else helion.Config.from_dict(knobs)
    launch = _issued_launch(
        kernel,
        config,
        args,
        tmp_path,
        over={"cute_flash_epi_stg": True} if staged else None,
    )
    device_kernel, as_bound, grid = launch
    (plan,) = device_kernel._helion_cute_wrapper_plans
    assert (plan["kind"], plan["dtype"]) == (kind, "cutlass.BFloat16")
    assert plan.get("epi_aux_tma", False) is staged
    assert plan.get("epi_aux0_dtype") == gate
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    for key in ("q_idx", "k_idx", "v_idx", "o_idx"):
        _refused_with(launch, (plan[key],), torch.float16)
    others = ("bias_idx", "lse_idx", "row_max_idx", "alibi_idx", "epi_aux0_idx")
    named = {key for key in others if key in plan}
    assert named == ({more[0]} if more else set())
    if more:
        key, other = more
        _refused_with(launch, (plan[key],), other)


def _backward_attention() -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """The attention example's backward kernel, as a kernel object of this
    module, and arguments for it: BF16 operands, FP32 log-sum-exp and delta."""
    example = import_path(EXAMPLES_DIR / "attention.py")
    kernel = helion.kernel(
        example.attention_backward.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        autotune_accuracy_check=False,
    )
    shape = (1, 4, 256, 64)
    q, k, v, o, do = (torch.empty(shape, dtype=torch.bfloat16) for _ in range(5))
    lse, delta = (torch.empty(shape[:-1]) for _ in range(2))
    return kernel, (q, k, v, o, lse, do, delta, 0.125)


def _flex_backward_attention() -> tuple[helion.Kernel[Any], tuple[Any, ...]]:
    """The flex attention example's backward kernel, as a kernel object of
    this module, and arguments for it under a causal mask: BF16 operands and
    an FP32 log-sum-exp."""
    example = import_path(EXAMPLES_DIR / "flex_attention.py")
    shipped = example.helion_flex_attention_backward_kernel
    kernel = Kernel(shipped.fn, settings=shipped.settings.copy(backend="cute"))
    q, k, v, do, out = (
        torch.empty(2, 4, 512, 64, dtype=torch.bfloat16) for _ in range(5)
    )
    mask = create_block_mask(_causal, None, None, 512, 512, device=_CPU, BLOCK_SIZE=128)
    args = example.flex_attention_backward_args(
        q, k, v, do, torch.empty(2, 4, 512), out, None, None, mask, 0.125, False
    )
    return kernel, args


# The backward attention kernels: the plan's kind and the config that selects
# the kernel (the bind's default config for the flex one, whose plan another
# function writes).
_BACKWARD: dict[str, tuple[str, dict[str, object] | None]] = {
    "fused": ("helion_flash_bwd", {"block_sizes": [128, 128]}),
    "row program": (
        "helion_flash_bwd_row_mma",
        {
            "block_sizes": [128, 128],
            "cute_flash_bwd_family": "row_mma",
            "cute_flash_bwd_row_kv": 16,
            "cute_flash_bwd_row_q_split": 4,
            "cute_flash_bwd_row_q_chunk": 64,
        },
    ),
    "flex": ("helion_flash_bwd", None),
}


@pytest.mark.cpu_render()
@pytest.mark.parametrize("body", list(_BACKWARD))
def test_a_backward_attention_launch_is_held_to_its_nine_types(
    body: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backward attention kernel is bound on BF16 operands: the fused
    kernel and the row program of the attention example, and the fused
    kernel of the flex attention example. Its plan names nine tensors and
    BF16. The launch that its host function issues is marshalled. An FP16
    tensor of the same sizes in the place of the query, the keys, the values
    or the gradient of the output, of the keys or of the values is refused
    where the launch is marshalled, and so is a BF16 tensor in the place of
    the FP32 log-sum-exp, delta or gradient of the query."""
    _marshalling_on_a_cpu(monkeypatch)
    kind, knobs = _BACKWARD[body]
    if body == "flex":
        kernel, args = _flex_backward_attention()
    else:
        kernel, args = _backward_attention()
    config = None if knobs is None else helion.Config.from_dict(knobs)
    launch = _issued_launch(kernel, config, args, tmp_path)
    device_kernel, as_bound, grid = launch
    (plan,) = device_kernel._helion_cute_wrapper_plans
    assert (plan["kind"], plan["dtype"]) == (kind, "cutlass.BFloat16")
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    for role in ("q", "k", "v", "do", "dk", "dv"):
        _refused_with(launch, (plan[f"{role}_idx"],), torch.float16)
    for role in ("lse", "delta", "dq"):
        assert as_bound[plan[f"{role}_idx"]].dtype == torch.float32
        _refused_with(launch, (plan[f"{role}_idx"],), torch.bfloat16)


@pytest.mark.cpu_render()
def test_an_fp16_output_that_no_plan_names_is_marshalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KNOWN_GAPS.md, cute-launch-takes-another-element-type: a tcgen05 GEMM
    that stores its output without a descriptor names its operands and not
    its output. Bound on BF16 tensors, its launch refuses an FP16 operand
    and is marshalled with an FP16 output of the same sizes. The repair of
    the gap turns the last line into a refusal."""
    _marshalling_on_a_cpu(monkeypatch)
    kernel = helion.kernel(
        plain_mm_into.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (
        torch.empty(4096, 1024, dtype=torch.bfloat16),
        torch.empty(1024, 8, dtype=torch.bfloat16)[:, :4],
        torch.empty(4096, 4, dtype=torch.bfloat16),
    )
    launch = _issued_launch(kernel, None, args, tmp_path)
    device_kernel, as_bound, grid = launch
    (ab,) = device_kernel._helion_cute_wrapper_plans
    assert (ab["kind"], ab["input_dtype"]) == ("tcgen05_ab_tma", "cutlass.BFloat16")
    assert {ab["lhs_idx"], ab["rhs_idx"]} == {0, 1} and as_bound[2] is args[2]
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    _refused_with(launch, (ab["lhs_idx"],), torch.float16)
    other = list(as_bound)
    other[2] = torch.empty_like(args[2], dtype=torch.float16)
    launcher._build_cute_schema_and_args(device_kernel, tuple(other), grid)


@pytest.mark.cpu_render()
def test_an_fp16_query_on_a_bf16_paged_attention_bind_is_marshalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KNOWN_GAPS.md, cute-launch-takes-another-element-type: the plans of a
    paged attention kernel name the tensors of its TensorMaps and every
    tensor of its program, and no element type. Bound on a BF16 query, its
    launch is marshalled, and so is that launch with FP16 tensors of the
    same sizes in the place of its BF16 query and output. The repair of the
    gap turns the last line into a refusal."""
    _marshalling_on_a_cpu(monkeypatch)
    bound = stream_bound(128)
    args = tuple(partition_attention_args(units=128, rows=8, heads=2))
    source = stream_render(bound, stream_config(cute_mma_dag_boundary_prefetch=8))
    device_kernel, as_bound, grid = _launch_of(
        source, bound.kernel.name, args, tmp_path
    )
    plans = device_kernel._helion_cute_wrapper_plans
    assert {plan["kind"] for plan in plans} == {
        "helion_paged_attention",
        "helion_mma_dag_alias",
    }
    assert launcher.cute_launch_descriptor(device_kernel).compiled_dtypes == ()
    launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
    other = tuple(
        torch.empty_like(value, dtype=torch.float16)
        if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16
        else value
        for value in as_bound
    )
    assert [value.dtype for value in other if isinstance(value, torch.Tensor)].count(
        torch.float16
    ) == 2
    launcher._build_cute_schema_and_args(device_kernel, other, grid)
