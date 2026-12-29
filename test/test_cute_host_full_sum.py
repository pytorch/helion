"""A host ``sum``/``mean`` of a 1-D FP32 tensor runs as one CuTe CTA with ATen's tree."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion._compiler.cute.host_full_sum import _divisor_inputs
from helion._compiler.cute.host_full_sum import prove_host_full_sum
from helion._testing import DEVICE
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl
from helion.runtime.cute import full_sum
from helion.runtime.cute.full_sum import full_sum_plan
from helion.runtime.cute.full_sum import try_full_sum
from helion.runtime.cute.paired_sum import _compatible_aten_sum

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# The rewrite is read from generated host code on CPU, on every Torch build;
# the ``cuda`` items run on the device, and those of them that launch the
# helper's kernel need the audited build.
pytestmark = [
    skipUnlessBackends("cute"),
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

_requires_pinned_aten_build = pytest.mark.skipif(
    not _compatible_aten_sum(), reason="host sum tails require the audited ATen build"
)


def _row_sum_total(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    total = torch.sum(out)
    return total, out


def _row_sum_mean(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    average = out.mean()
    return average, out


def _row_sum_returned_mean(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out.mean()


def _row_sum_returned_tuple(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return torch.sum(out), out


def _row_sum_half(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float16, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1).to(torch.float16)
    total = torch.sum(out)
    return total, out


def _row_sum_dim(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    total = torch.sum(out, dim=0)
    return total, out


def _row_sum_input(x: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, ...]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1) + bias[tile]
    # Any 1-D FP32 tensor is admitted, not only kernel outputs.
    offset = bias.sum()
    return out, offset


def _row_sum_shadowed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    _cute_try_full_sum = torch.sum(out)
    return _cute_try_full_sum, out


def _row_sum_scaled(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    # kl_div's ``batchmean``: ATen multiplies the sum by the FP32 reciprocal.
    total = torch.sum(out) / x.size(0)
    return total, out


def _row_sum_by_mode(x: torch.Tensor, reduction: str) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    if reduction == "batchmean":
        total = torch.sum(out) / (x.size(0) * 2)
    elif reduction == "sum":
        total = torch.sum(out)
    else:
        total = out.mean()
    return total


def _row_sum_tensor_divisor(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    total = torch.sum(out) / scale
    return total, out


def _row_sum_call_divisor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    total = torch.sum(out) / float(x.size(0))
    return total, out


def _row_sum_rebound(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    # The sum takes the name of its operand.
    out = torch.sum(out)
    return out  # noqa: RET504


def _row_sum_divisor_rebound(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    count = x.size(0)
    # The quotient takes the name of its divisor.
    count = torch.sum(out) / count
    return count, out


def _kernel(fn: Callable[..., Any], **settings: Any) -> Kernel:
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        **settings,
    )


def _bind(fn: Callable[..., object], *args: object) -> BoundKernel:
    return cpu_bind(_kernel(fn, autotune_effort="full"), args)


def _host_code(bound: BoundKernel, layout: str) -> str:
    config = bound.config_spec.default_config()
    if bound.config_spec.cute_host_paired_sum_available:
        config.config["cute_host_paired_sum"] = layout
    else:
        assert layout == "off"
    module = ast.parse(bound.to_code(config))
    host = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and not node.decorator_list
    )
    return ast.unparse(host)


def _width(numel: int) -> int:
    plan = full_sum_plan(numel)
    assert plan is not None
    return plan.width


def test_plan_mirrors_aten_vectorized_block_width() -> None:
    assert full_sum_plan(127) is None
    assert (_width(128), _width(130)) == (32, 32)
    assert _width(512) == 128
    assert _width(2048) == 512
    assert _width(65536) == 512
    # 512 lanes with 256 values each: ATen accumulates across CTAs instead.
    assert full_sum_plan(512 * 256) is None
    plan = full_sum_plan(1000)
    assert plan is not None
    assert plan.factor == float((torch.tensor(1.0) / torch.tensor(1000.0)).item())


@pytest.mark.parametrize("layout", ["mapped", "narrow"])
@skipIfRefEager("generates code")
def test_assigned_sum_and_mean_call_the_helper_with_the_original_fallback(
    layout: str,
) -> None:
    with mock_cuda_unavailable():
        for fn, mean, original in (
            (_row_sum_total, False, "total = torch.sum(out)"),
            (_row_sum_mean, True, "average = out.mean()"),
        ):
            bound = _bind(fn, torch.empty((256, 32), dtype=torch.bfloat16))
            assert bound.config_spec.cute_host_paired_sum_available
            assert bound.host_function is not None
            proof = prove_host_full_sum(bound.host_function)
            assert [(site.source, site.mean) for site in proof.sites] == [("out", mean)]
            code = _host_code(bound, layout)
            target = original.split(" = ")[0]
            assert (
                f"{target} = _cute_try_full_sum(out, mean={mean!r}, "
                "_launcher=_launcher)" in code
            )
            assert f"if {target} is None:\n        {original}" in code
            assert code.count(original) == 1


@skipIfRefEager("generates code")
def test_returned_sum_and_tuple_are_rewritten() -> None:
    with mock_cuda_unavailable():
        bound = _bind(_row_sum_returned_mean, torch.empty((256, 32)))
        code = _host_code(bound, "mapped")
        assert "_helion_full_sum = _cute_try_full_sum(out, mean=True" in code
        assert "if _helion_full_sum is None:\n        return out.mean()" in code
        assert code.rstrip().endswith("return _helion_full_sum")
        bound = _bind(_row_sum_returned_tuple, torch.empty((256, 32)))
        code = _host_code(bound, "narrow")
        assert "_helion_full_sum = _cute_try_full_sum(out, mean=False" in code
        assert (
            "if _helion_full_sum is None:\n        return (torch.sum(out), out)" in code
        )
        assert code.rstrip().endswith("return (_helion_full_sum, out)")


@skipIfRefEager("generates code")
def test_kernel_inputs_are_admitted() -> None:
    with mock_cuda_unavailable():
        bound = _bind(_row_sum_input, torch.empty((256, 32)), torch.empty((256,)))
        code = _host_code(bound, "mapped")
        assert "offset = _cute_try_full_sum(bias, mean=False" in code
        assert "if offset is None:\n        offset = bias.sum()" in code


@skipIfRefEager("generates code")
def test_knob_off_keeps_the_host_call_and_is_seeded() -> None:
    from helion._compiler.autotuner_heuristics import compiler_seed_configs

    with mock_cuda_unavailable():
        bound = _bind(_row_sum_total, torch.empty((256, 32), dtype=torch.bfloat16))
        code = _host_code(bound, "off")
        assert "_cute_try_full_sum" not in code and "total = torch.sum(out)" in code
        assert bound.host_function is not None
        with bound.env:
            seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        assert {seed.config.get("cute_host_paired_sum") for seed in seeds} >= {
            "mapped",
            "narrow",
        }


def _check_the_divisor_is_read_once(host_code: str) -> None:
    """Replay ``total = torch.sum(out) / x.size(0)`` as rendered.

    A size override that zeroes the operand must run once after the sum,
    including on the build that normally fuses division.
    """

    class Sized:
        reads = 0

        def size(self, dim: int) -> int:
            assert dim == 0
            self.reads += 1
            out.zero_()
            return 4

    code = compile(_helper_call_and_guard(host_code), "<host tail>", "exec")
    for compatible in (False, True):
        out = torch.arange(8.0)
        x = Sized()
        namespace: dict[str, object] = {
            "torch": torch,
            "_launcher": None,
            "_cute_try_full_sum": try_full_sum,
            "out": out,
            "x": x,
        }
        with patch.object(full_sum, "_compatible_aten_sum", return_value=compatible):
            exec(code, namespace)
        total = namespace["total"]
        assert x.reads == 1
        assert isinstance(total, torch.Tensor) and total.item() == 7.0
    fused = torch.tensor(-1.0)

    def answers(
        tensor: torch.Tensor,
        *,
        divisor_fn: Callable[[], object],
        divisor_inputs: tuple[tuple[object, str | None], ...],
        **kwargs: object,
    ) -> torch.Tensor:
        assert full_sum._plain_divisor_inputs(divisor_inputs)
        assert divisor_fn() == 4
        return fused

    namespace.update(x=torch.empty(4), _cute_try_full_sum=answers)
    exec(code, namespace)
    assert namespace["total"] is fused


@skipIfRefEager("generates code")
def test_sum_divided_by_a_host_scalar_passes_the_divisor() -> None:
    with mock_cuda_unavailable():
        bound = _bind(_row_sum_scaled, torch.empty((256, 32)))
        assert bound.host_function is not None
        proof = prove_host_full_sum(bound.host_function)
        assert [(site.source, site.mean, site.divisor) for site in proof.sites] == [
            ("out", False, "x.size(0)")
        ]
        code = _host_code(bound, "mapped")
        assert (
            "total = _cute_try_full_sum(out, mean=False, "
            "divisor_fn=lambda: x.size(0), divisor_inputs=((x, 'size'),), _launcher=_launcher)"
            in code
        )
        assert "if total is None:\n        total = torch.sum(out) / x.size(0)" in code
        _check_the_divisor_is_read_once(code)
        # A ``str`` argument keys the kernel by value: the selected branch is
        # the only one left, with its own site form.
        for mode, divisor, original in (
            ("batchmean", "x.size(0) * 2", "total = torch.sum(out) / (x.size(0) * 2)"),
            ("sum", None, "total = torch.sum(out)"),
            ("mean", None, "total = out.mean()"),
        ):
            bound = _bind(_row_sum_by_mode, torch.empty((256, 32)), mode)
            assert bound.host_function is not None
            proof = prove_host_full_sum(bound.host_function)
            assert [(site.mean, site.divisor) for site in proof.sites] == [
                (mode == "mean", divisor)
            ]
            code = _host_code(bound, "narrow")
            assert "if reduction ==" not in code
            assert f"if total is None:\n        {original}" in code


@pytest.mark.parametrize(
    "fn,args",
    [
        (_row_sum_half, ()),
        (_row_sum_dim, ()),
        (_row_sum_shadowed, ()),
        (_row_sum_tensor_divisor, (torch.empty(()),)),
        (_row_sum_call_divisor, ()),
    ],
    ids=[
        "fp16 source",
        "sum over dim",
        "helper name bound",
        "tensor divisor",
        "call in the divisor",
    ],
)
@skipIfRefEager("generates code")
def test_unproven_sites_keep_the_host_call(
    fn: Callable[..., object], args: tuple[object, ...]
) -> None:
    with mock_cuda_unavailable():
        bound = _bind(fn, torch.empty((256, 32)), *args)
        assert bound.host_function is not None
        assert not prove_host_full_sum(bound.host_function).sites
        assert not bound.config_spec.cute_host_paired_sum_available
        assert "_cute_try_full_sum(" not in _host_code(bound, "off")


def _helper_call_and_guard(host_code: str) -> ast.Module:
    """The helper call of a rendered host function's one site and its ``if``."""
    (host,) = ast.parse(host_code).body
    assert isinstance(host, ast.FunctionDef)
    (index,) = [
        index
        for index, statement in enumerate(host.body)
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Call)
        and ast.unparse(statement.value.func) == "_cute_try_full_sum"
    ]
    return ast.Module(host.body[index : index + 2], [])


@skipIfRefEager("generates code")
def test_a_sum_that_reads_its_target_keeps_it_for_the_fallback() -> None:
    # ``out = torch.sum(out)``, or a divisor of the target's name: the
    # helper's answer goes to a name of its own, so the original statement
    # still finds its operand when the helper declines. With the target as
    # the helper's result the fallback read None.
    fused = torch.tensor(-1.0)
    for fn, name, start, expected in (
        (_row_sum_rebound, "out", {"out": torch.arange(8.0)}, 28.0),
        (
            _row_sum_divisor_rebound,
            "count",
            {"out": torch.arange(8.0), "count": 4},
            7.0,
        ),
    ):
        bound = _bind(fn, torch.empty((256, 32)))
        tail = _helper_call_and_guard(_host_code(bound, "mapped"))
        call, guard = tail.body
        assert ast.unparse(call).startswith("_helion_full_sum = ")
        assert ast.unparse(guard).startswith("if _helion_full_sum is None:")
        code = compile(tail, "<host tail>", "exec")
        for answer in (None, fused):
            namespace: dict[str, object] = {
                "torch": torch,
                "_launcher": None,
                "_cute_try_full_sum": lambda *args, answer=answer, **kwargs: answer,
                **start,
            }
            exec(code, namespace)
            result = namespace[name]
            if answer is None:
                assert isinstance(result, torch.Tensor) and result.item() == expected
            else:
                assert result is fused


def _uncalled() -> object:
    raise AssertionError("the divisor must not be evaluated")


class _Doubled(float):
    """A ``float`` whose ``float()`` is not the value it stores."""

    def __float__(self) -> float:
        return 2 * float.__float__(self)


class _Shifted(int):
    """An ``int`` whose ``float()`` and index are not the value it stores."""

    def __float__(self) -> float:
        return 1.0 + int.__index__(self)

    def __index__(self) -> int:
        return 1 + int.__int__(self)


# Divisors that tell the ways to take an FP32 reciprocal apart: FP32 of the
# FP64 reciprocal (ATen's), or one by the divisor's FP32 value. ``1.1`` is no
# FP32 number, and the integers have more than 24 bits; the last is one that
# ATen wraps as an unsigned 64-bit number.
_WIDE = 2**54 + 2**30 + 1
_TELLING_DIVISORS = (
    1.1,
    0.03,
    16.1,
    2**24 + 1,
    _WIDE,
    -(2**24) - 1,
    2**63 + 2**40 + 1,
)


def test_the_reciprocal_is_of_the_value_aten_reads() -> None:
    assert full_sum._reciprocal_factor(4) == 0.25
    assert full_sum._reciprocal_factor(0.25) == 4.0
    # The FP64 reciprocal, narrowed: one by FP32 ``1.1`` is 0.9090908765792847,
    # and one by the FP32 value of the wide integer, cast from int64 in one
    # rounding or by way of FP64, is 2**-54 - 2**-77 or 2**-54.
    assert full_sum._reciprocal_factor(1.1) == 0.9090909361839294
    assert full_sum._reciprocal_factor(_WIDE) == 2.0**-54 - 2.0**-78
    # The integers that ATen wraps, signed and unsigned 64-bit.
    assert full_sum._reciprocal_factor(-(2**63)) == -(2.0**-63)
    assert full_sum._reciprocal_factor(2**63) == 2.0**-63
    assert full_sum._reciprocal_factor(2**64 - 1) == 2.0**-64
    # ATen reads what an instance of a subclass stores, whatever its
    # ``__float__`` or ``__index__`` answer.
    assert full_sum._reciprocal_factor(_Doubled(2.0)) == 0.5
    assert full_sum._reciprocal_factor(_Shifted(4)) == 0.25
    # No CPU scalar of the quotient's form, or an integer that ATen raises
    # for.
    for value in (
        True,
        None,
        "4",
        torch.tensor(4.0),
        4 + 0j,
        -(2**63) - 1,
        2**64,
        1 << 80,
    ):
        assert full_sum._reciprocal_factor(value) is None


def test_runtime_helper_declines_unsupported_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no launch expected")

    # The helper asks the library build first: admit it, so that an unaudited
    # build is not what declines these calls.
    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    for tensor in (
        torch.zeros(128),  # cpu
        torch.zeros(128, device=torch.device("meta")),
    ):
        assert try_full_sum(tensor, mean=False, _launcher=forbidden) is None


def test_only_plain_divisor_inputs_can_be_read_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _divisor_inputs("cfg.n") is None
    assert _divisor_inputs("cfg[0] * 2") is None
    assert _divisor_inputs("cfg.x.size(0)") is None
    assert _divisor_inputs("x.shape[0] * 2") == "((x, 'shape'),)"
    assert (
        _divisor_inputs("x.size(n) * count") == "((n, None),(x, 'size'),(count, None),)"
    )
    x = torch.ones(4)
    assert full_sum._plain_divisor_inputs(((x, "size"), (2, None)))
    assert not full_sum._plain_divisor_inputs(((_Shifted(4), None),))
    assert not full_sum._plain_divisor_inputs(((torch.nn.Parameter(x), "size"),))
    assert not full_sum._plain_divisor_inputs(((x, None),))
    monkeypatch.setattr(x, "size", _uncalled)
    assert not full_sum._plain_divisor_inputs(((x, "size"),))
    monkeypatch.setattr(torch.Tensor, "size", _uncalled)
    assert not full_sum._plain_divisor_inputs(((torch.ones(1), "size"),))


@pytest.mark.parametrize("on_class", [False, True])
def test_operand_method_cannot_replace_a_checked_divisor(
    monkeypatch: pytest.MonkeyPatch, on_class: bool
) -> None:
    out = torch.ones(128)
    x = torch.empty(2)

    # Like out.size on CUDA, _ordinary_tensor's is_neg runs after the
    # divisor check, but even on CPU. The original sum calls neither.
    def is_neg(*args: object) -> bool:
        monkeypatch.setattr(x, "size", lambda dim: 1)
        return False

    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    monkeypatch.setattr(torch.Tensor if on_class else out, "is_neg", is_neg)
    total = try_full_sum(
        out,
        mean=False,
        divisor_fn=lambda: x.size(0),
        divisor_inputs=((x, "size"),),
        _launcher=_uncalled,
    )
    assert total is None
    assert (torch.sum(out) / x.size(0)).item() == 64


def test_runtime_helper_leaves_the_divisor_to_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[int] = []

    def read() -> int:
        reads.append(4)
        return 4

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no launch expected")

    cpu = torch.zeros(128)
    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: False)
    assert try_full_sum(cpu, mean=False, divisor_fn=read, _launcher=forbidden) is None
    assert reads == []
    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    assert try_full_sum(cpu, mean=False, divisor_fn=read, _launcher=forbidden) is None
    assert (
        try_full_sum(
            cpu,
            mean=False,
            divisor_fn=read,
            divisor_inputs=((4, None),),
            _launcher=forbidden,
        )
        is None
    )
    assert reads == []


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_runtime_helper_declines_unsupported_device_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no launch expected")

    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    for tensor in (
        torch.zeros(64, device=DEVICE),  # ATen does not vectorize
        torch.zeros(129, device=DEVICE)[1:],  # misaligned head
        torch.zeros(256, device=DEVICE)[::2],  # strided
        torch.zeros((128, 1), device=DEVICE),  # rank: every other proof holds
        torch.zeros(128, device=DEVICE, dtype=torch.float16),
        torch.zeros(128, device=DEVICE, requires_grad=True),
    ):
        assert try_full_sum(tensor, mean=False, _launcher=forbidden) is None
    tensor = torch.zeros(128, device=DEVICE)
    # A divisor ATen would not treat as a CPU scalar, or one on a mean.
    for divisor in (torch.tensor(2.0), True):
        assert (
            try_full_sum(tensor, mean=False, divisor=divisor, _launcher=forbidden)
            is None
        )
    assert try_full_sum(tensor, mean=True, divisor=2, _launcher=forbidden) is None


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_runtime_helper_takes_the_divisor_as_a_function_or_a_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The launcher is a stand-in, so that the test runs on every Torch build.
    launches: list[tuple[object, ...]] = []
    reads: list[object] = []

    def launcher(kernel: object, grid: object, *args: object, **kwargs: object) -> None:
        launches.append(args)

    def read() -> object:
        reads.append(4)
        return 4

    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    tensor = torch.arange(128, device=DEVICE, dtype=torch.float32)
    # Older generated lambdas carry no proof and must never be evaluated.
    assert try_full_sum(tensor, mean=False, _launcher=launcher, divisor_fn=read) is None
    assert reads == [] and launches == []
    # The sum itself qualifies for fusion. A metadata override can mutate
    # its input and must therefore run in the fallback after torch.sum.
    x = torch.empty(2, device=DEVICE)

    def size(dim: int) -> int:
        reads.append(dim)
        tensor.zero_()
        return 2

    monkeypatch.setattr(x, "size", size)
    total = try_full_sum(
        tensor,
        mean=False,
        _launcher=launcher,
        divisor_fn=lambda: x.size(0),
        divisor_inputs=((x, "size"),),
    )
    assert total is None and launches == []
    total = torch.sum(tensor) / x.size(0)
    assert reads == [0] and total.item() == sum(range(128)) / 2
    reads.clear()
    for divisor, expected in (
        (
            {
                "divisor_fn": lambda: tensor.size(0),
                "divisor_inputs": ((tensor, "size"),),
            },
            1.0 / 128,
        ),
        ({"divisor": 4}, 0.25),
        ({"divisor": _Doubled(2.0)}, 0.5),
        ({"divisor": _Shifted(4)}, 0.25),
    ):
        total = try_full_sum(tensor, mean=False, _launcher=launcher, **divisor)
        assert total is not None and total.shape == ()
        source, output, numel, width, factor, scaled = launches.pop()
        assert source is tensor and (numel, factor, scaled) == (128, expected, True)
    assert reads == []


@pytest.mark.cuda
@_requires_pinned_aten_build
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_reciprocal_is_the_one_aten_multiplies_by() -> None:
    # On the build whose sums the helper answers: ATen's own quotient of one
    # by the divisor is the factor, and its quotient of other numbers is
    # their FP32 product with it, which is what the helper's kernel computes.
    torch.manual_seed(17)
    one = torch.ones((), device=DEVICE, dtype=torch.float32)
    values = torch.randn(4096, device=DEVICE, dtype=torch.float32) * 1000
    for divisor in (
        *_TELLING_DIVISORS,
        3,
        1037,
        2**62 + 12345,
        0.3,
        1e-7,
        1e30,
        1e300,
        1e-300,
        0.0,
        -0.0,
        _Doubled(1.1),
        _Shifted(2**24 + 1),
    ):
        factor = full_sum._reciprocal_factor(divisor)
        assert factor == (one / divisor).item(), divisor
        scaled = values * torch.tensor(factor, device=DEVICE, dtype=torch.float32)
        assert torch.equal(scaled, values / divisor), divisor
    for divisor in (-(2**63) - 1, 2**64):
        with pytest.raises((RuntimeError, OverflowError)):
            one / divisor


def test_runtime_helper_declines_under_a_mode_before_any_tensor_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A divisor's reciprocal is computed with tensors. Under a mode of the
    # caller the helper must decline before it: the mode would see those
    # operations, and a device mode would move or refuse them.
    class FunctionMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            raise AssertionError("the helper called a torch function under a mode")

    class DispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError("the helper dispatched an operation under a mode")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no launch expected")

    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: True)
    tensor = torch.zeros(128)
    for divisor in (
        {"divisor": 2},
        {"divisor_fn": _uncalled, "divisor_inputs": ((2, None),)},
    ):
        with patch.object(
            full_sum, "_ordinary_tensor", wraps=full_sum._ordinary_tensor
        ) as inspect:
            # Both calls must get past the divisor checks outside a mode.
            assert (
                try_full_sum(tensor, mean=False, _launcher=forbidden, **divisor) is None
            )
            inspect.assert_called_once_with(tensor)
            inspect.reset_mock()
            for mode in (FunctionMode(), DispatchMode(), torch.device("meta")):
                with mode:
                    assert (
                        try_full_sum(tensor, mean=False, _launcher=forbidden, **divisor)
                        is None
                    )
            inspect.assert_not_called()


def test_runtime_helper_declines_an_unaudited_build_before_every_other_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("an unaudited build must decline first")

    # The proofs cost host time on every call of the kernel; on a build that
    # admits no call they must not run. Neither the divisor, the dispatch
    # state nor the argument is read: the argument here is no tensor.
    monkeypatch.setattr(full_sum, "_compatible_aten_sum", lambda: False)
    monkeypatch.setattr(torch._C, "_is_torch_function_mode_enabled", forbidden)
    monkeypatch.setattr(full_sum, "_reciprocal_factor", forbidden)
    monkeypatch.setattr(full_sum, "_get_current_dispatch_mode_stack", forbidden)
    monkeypatch.setattr(full_sum, "_ordinary_tensor", forbidden)
    assert (
        try_full_sum(
            object(),
            mean=False,
            divisor_fn=_uncalled,
            _launcher=forbidden,
        )
        is None
    )


@pytest.mark.cuda
@_requires_pinned_aten_build
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "rows", [128, 129, 130, 131, 132, 255, 256, 1000, 2048, 4096, 16383, 16384, 65536]
)
@pytest.mark.parametrize("mean", [False, True])
def test_total_is_bit_identical_to_torch(rows: int, mean: bool) -> None:
    torch.manual_seed(rows)
    x = torch.randn((rows, 64), device=DEVICE, dtype=torch.bfloat16) * 1000
    fn = _row_sum_mean if mean else _row_sum_total
    probe = _kernel(fn, autotune_effort="none")
    config = probe.bind((x,)).config_spec.default_config()
    config.config["cute_host_paired_sum"] = "mapped"
    kernel = _kernel(fn, config=config)
    for _ in range(3):
        total, out = kernel(x)
        expected = out.mean() if mean else torch.sum(out)
        assert total.shape == () and total.dtype == torch.float32
        assert torch.equal(total, expected), (rows, mean, total.item(), expected.item())


@pytest.mark.cuda
@_requires_pinned_aten_build
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [128, 255, 1000, 4096, 16383])
def test_scaled_total_is_bit_identical_to_torch(rows: int) -> None:
    torch.manual_seed(rows)
    x = torch.randn((rows, 64), device=DEVICE, dtype=torch.bfloat16) * 1000
    config = (
        _kernel(_row_sum_scaled, autotune_effort="none")
        .bind((x,))
        .config_spec.default_config()
    )
    config.config["cute_host_paired_sum"] = "mapped"
    kernel = _kernel(_row_sum_scaled, config=config)
    for _ in range(3):
        total, out = kernel(x)
        expected = torch.sum(out) / rows
        assert total.shape == () and total.dtype == torch.float32
        assert torch.equal(total, expected), (rows, total.item(), expected.item())


@pytest.mark.cuda
@_requires_pinned_aten_build
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_divisor_values_share_one_compiled_kernel() -> None:
    from helion._compiler.cute.full_sum_runtime import full_sum_kernel
    from helion.runtime import default_cute_launcher

    torch.manual_seed(1037)
    # A length no other test reduces: its ``(numel, width, scale)`` kernel is
    # compiled here, once, and the runtime factor serves every divisor.
    x = torch.randn(1037, device=DEVICE) * 1000
    compiled = getattr(full_sum_kernel, "_helion_cute_compiled_launchers", {})
    before = len(compiled)
    sizes = []
    # 1.1 and 2**24 + 1 are no FP32 numbers: their reciprocal is ATen's only
    # when it is taken in FP64.
    for divisor in (3, 7, 0.25, 1037, 1.1, 2**24 + 1):
        total = try_full_sum(
            x, mean=False, divisor=divisor, _launcher=default_cute_launcher
        )
        assert total is not None
        assert torch.equal(total, torch.sum(x) / divisor), divisor
        sizes.append(len(full_sum_kernel._helion_cute_compiled_launchers))
    assert sizes == [before + 1] * 6, sizes


@pytest.mark.cuda
@_requires_pinned_aten_build
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_returned_forms_match_torch_on_gpu() -> None:
    torch.manual_seed(5)
    x = torch.randn((1000, 64), device=DEVICE) * 1000
    for fn in (_row_sum_returned_mean, _row_sum_returned_tuple):
        config = (
            _kernel(fn, autotune_effort="none").bind((x,)).config_spec.default_config()
        )
        config.config["cute_host_paired_sum"] = "narrow"
        kernel = _kernel(fn, config=config)
        result = kernel(x)
        if isinstance(result, tuple):
            total, out = result
            assert torch.equal(total, torch.sum(out))
        else:
            assert torch.equal(result, x.sum(-1).mean())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_short_tensor_runs_the_original_call() -> None:
    x = torch.randn((64, 32), device=DEVICE)
    config = (
        _kernel(_row_sum_total, autotune_effort="none")
        .bind((x,))
        .config_spec.default_config()
    )
    config.config["cute_host_paired_sum"] = "mapped"
    kernel = _kernel(_row_sum_total, config=config)
    with patch(
        "helion._compiler.cute.full_sum_runtime.full_sum_kernel",
        side_effect=AssertionError("no launch expected"),
    ):
        total, out = kernel(x)
    assert torch.equal(total, torch.sum(out))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_declined_sum_that_reads_its_target_runs_the_original_call() -> None:
    # 64 rows: ATen does not vectorize such a sum, so the helper declines it
    # on every build and the original statement runs.
    x = torch.randn((64, 32), device=DEVICE)
    results = []
    for fn in (_row_sum_rebound, _row_sum_divisor_rebound):
        config = (
            _kernel(fn, autotune_effort="none").bind((x,)).config_spec.default_config()
        )
        config.config["cute_host_paired_sum"] = "mapped"
        results.append(_kernel(fn, config=config)(x))
    total, (quotient, out) = results
    assert torch.equal(quotient, torch.sum(out) / 64)
    assert torch.equal(total, torch.sum(out))
