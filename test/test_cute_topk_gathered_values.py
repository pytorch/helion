"""Register top-k whose selected indices read other values of the row: the scores
of a mixture's experts, which are chosen by score plus bias."""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import pairwise
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import EnumFragment
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipIfRefEagerMark("reads generated code")]


def route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> None:
    for t in hl.tile(logits.size(0)):
        s = torch.sigmoid(logits[t, :])
        _, at = torch.topk(s + bias[None, :], ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        picked = torch.gather(s, 1, at)
        weights[t, :] = picked * (scale / picked.sum(-1, keepdim=True))


def centered(
    logits: torch.Tensor,
    bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> None:
    """The value read holds a reduction of the whole row; the least are selected."""
    for t in hl.tile(logits.size(0)):
        x = logits[t, :] - logits[t, :].amax(-1, keepdim=True)
        _, at = torch.topk(x * bias[None, :], ids.size(1), dim=-1, largest=False)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(x, 1, at) * scale


def normalized(
    logits: torch.Tensor,
    bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> None:
    """The value read holds reductions that the selection does not compute."""
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        _, at = torch.topk(x + bias[None, :], ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(torch.softmax(x, -1), 1, at) * scale


def offset_by_row(
    logits: torch.Tensor,
    bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> None:
    """The value read and what follows it read one number at an index of the row."""
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        b = bias[t.index // 2][:, None]
        _, at = torch.topk(-x, ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(x + b, 1, at) * (b * scale)


KERNELS = [route, centered, normalized, offset_by_row]


def _bind(
    kernel: object, args: tuple[object, ...]
) -> helion.runtime.kernel.BoundKernel:
    made = helion.kernel(kernel, backend="cute", static_shapes=True)  # type: ignore[call-overload]
    return cpu_bind(made, args) if args[0].device.type == "cpu" else made.bind(args)  # type: ignore[attr-defined]


def _args(k: int, device: torch.device | str) -> tuple[object, ...]:
    gen = torch.Generator(device).manual_seed(0)
    return (
        torch.randn(48, 100, generator=gen, device=device),
        torch.rand(100, generator=gen, device=device) + 0.1,
        torch.empty(48, k, dtype=torch.int32, device=device),
        torch.empty(48, k, device=device),
        2.0,
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_takes_the_register_selection(kernel: object) -> None:
    bound = _bind(kernel, _args(8, "cpu"))
    config = bound.config_spec.default_config()
    assert "cute_topk_lanes_per_row" in config.config
    code = bound.to_code(config)
    # (What a computed row took before: the program in shared memory.)
    assert "fragment_topk" not in code
    assert "row_gathered_values" in code


def test_outputs_that_may_overlap_the_row_keep_the_program_in_shared_memory() -> None:
    logits, bias, ids, _weights, scale = _args(8, "cpu")
    assert isinstance(logits, torch.Tensor)
    # (Memory of the row, in a tensor that shares no storage with it by name.)
    overlapping = torch.from_dlpack(logits)[:, :8]
    for bound in (
        _bind(route, (logits, bias, ids, overlapping, scale)),
        _bind(selected, (logits, bias, ids, overlapping)),
    ):
        config = bound.config_spec.default_config()
        assert "cute_topk_lanes_per_row" not in config.config
        assert "fragment_topk" in bound.to_code(config)


def selected(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    """A computed ranking without a gather."""
    for t in hl.tile(logits.size(0)):
        best, at = torch.topk(logits[t, :] + bias[None, :], ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = best


def paged(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    """The value read is a number of an unsigned type."""
    for t in hl.tile(logits.size(0)):
        _, at = torch.topk(logits[t, :] * 2.0, ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(bias[t, :].to(torch.int32), 1, at)


def widened(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        _, at = torch.topk(x + bias[None, :], 1, dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(x, 1, at)


def widened_selection(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    for t in hl.tile(logits.size(0)):
        best, at = torch.topk(logits[t, :], 1, dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = best


def offset_by_the_sum(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    """Zero whatever the sum of the row rounds to, if it has one value."""
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        s = x.sum(-1, keepdim=True)
        _, at = torch.topk(-x.abs(), ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(x + s, 1, at) - s


def tuned(
    logits: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> None:
    """A tunable among 16-bit values, which its own statement rounds."""
    big = hl.register_tunable("big", EnumFragment((2**31 + 129, 3)))
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        _, at = torch.topk(x + bias[None, :], ids.size(1), dim=-1)
        ids[t, :] = at.to(torch.int32)
        weights[t, :] = torch.gather(x, 1, at) - big


def shifted(
    logits: torch.Tensor,
    bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    offset: int,
    scale: float,
) -> None:
    """Numbers of the caller among 16-bit values."""
    for t in hl.tile(logits.size(0)):
        x = logits[t, :]
        _, at = torch.topk(x + bias[None, :], ids.size(1), dim=-1, largest=False)
        ids[t, :] = at.to(torch.int32)
        picked = torch.gather(x, 1, at)
        weights[t, :] = (picked - offset) * scale


COARSE = {
    "cute_topk_lanes_per_row": 16,
    "cute_topk_selection_layout": "distributed",
    "cute_topk_key_dtype": "int64",
    "cute_topk_coarse_keys": True,
}


def _check(kernel: object, args: tuple[object, ...], layout: str) -> None:
    outs = [args[2], args[3]]
    helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*args)  # type: ignore[call-overload]
    want = [out.clone() for out in outs]  # type: ignore[attr-defined]
    for out in outs:
        out.fill_(-7)  # type: ignore[attr-defined]
    bound = _bind(kernel, args)
    config = bound.config_spec.default_config()
    if layout == "coarse":
        config.config.update(COARSE)
    elif "cute_topk_selection_layout" in config.config:
        config.config["cute_topk_selection_layout"] = layout
    config = bound.config_spec.normalized_config(config)
    assert "row_selected_indices" in bound.to_code(config)
    bound.compile_config(config)(*args)
    assert torch.equal(outs[0], want[0])  # type: ignore[arg-type]
    exact = want[1].dtype != torch.float32
    torch.testing.assert_close(
        outs[1], want[1], rtol=0 if exact else 1e-5, atol=0 if exact else 1e-6
    )


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel,layout,k",
    # Every kernel with each layout and each k: one, a partial and a full group.
    pairwise(kernel=KERNELS, layout=["replicated", "distributed"], k=[1, 5, 8]),
)
def test_matches_reference(kernel: object, layout: str, k: int) -> None:
    _check(kernel, _args(k, DEVICE), layout)


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel,layout",
    [
        *((widened, layout) for layout in ("replicated", "distributed")),
        *((widened_selection, layout) for layout in ("replicated", "distributed")),
        (widened_selection, "coarse"),
    ],
)
def test_one_value_fills_a_row(kernel: object, layout: str) -> None:
    logits, bias, _ids, _weights, _scale = _args(1, DEVICE)
    assert isinstance(logits, torch.Tensor)
    ids = torch.empty_like(logits, dtype=torch.int32)
    _check(kernel, (logits, bias, ids, torch.empty_like(logits)), layout)


def test_one_value_by_coarse_keys() -> None:
    """The keys of a row of fp32 numbers in 32 bits first, the ties after."""
    logits, bias, _ids, _weights, _scale = _args(1, "cpu")
    assert isinstance(logits, torch.Tensor)
    out = torch.empty_like(logits)
    args = logits, bias, torch.empty_like(logits, dtype=torch.int32), out
    bound = _bind(widened_selection, args)
    config = bound.config_spec.default_config()
    config.config.update(COARSE)
    config = bound.config_spec.normalized_config(config)
    assert config.config["cute_topk_coarse_keys"]
    assert "topk_keys = cute.make_rmem_tensor(" in bound.to_code(config)


def test_a_rounded_tunable_is_defined() -> None:
    logits, bias, ids, _weights, _scale = _args(8, "cpu")
    assert isinstance(logits, torch.Tensor) and isinstance(bias, torch.Tensor)
    row = logits.to(torch.bfloat16)
    args = row, bias.to(torch.bfloat16), ids, row[:, :8].clone()
    bound = _bind(tuned, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "row_gathered_values" in code
    body = ast.parse(code)
    names = [node for node in ast.walk(body) if isinstance(node, ast.Name)]
    made = {node.id for node in names if isinstance(node.ctx, ast.Store)}
    read = {node.id for node in names if isinstance(node.ctx, ast.Load)}
    assert {name for name in read if name.startswith("big")} <= made


@skipIfNotCUDA()
@pytest.mark.cuda
def test_an_unsigned_value_keeps_its_high_bit() -> None:
    logits, _bias, ids, _weights, _scale = _args(8, DEVICE)
    assert isinstance(logits, torch.Tensor)
    page = torch.arange(4800, device=DEVICE).view(48, 100).to(torch.uint8)
    weights = torch.empty(48, 8, dtype=torch.int32, device=DEVICE)
    _check(paged, (logits, page, ids, weights), "replicated")


@skipIfNotCUDA()
@pytest.mark.cuda
def test_a_reduction_has_one_value() -> None:
    _logits, bias, ids, weights, _scale = _args(4, DEVICE)
    row = torch.zeros(48, 100, device=DEVICE)
    row[:, 0], row[:, 2], row[:, 3] = 2.0**26, -(2.0**26), 1.0
    bound = _bind(offset_by_the_sum, (row, bias, ids, weights))
    config = bound.config_spec.default_config()
    config.config.update(
        cute_topk_lanes_per_row=16,
        cute_topk_vector_width=8,
        cute_topk_output_vector_width=1,
    )
    config = bound.config_spec.normalized_config(config)
    assert "row_gathered_values" in bound.to_code(config)
    bound.compile_config(config)(row, bias, ids, weights)
    assert isinstance(weights, torch.Tensor)
    assert not weights.any()


@skipIfNotCUDA()
@pytest.mark.cuda
def test_numbers_of_the_caller_among_bf16_values() -> None:
    logits, bias, ids, _weights, _scale = _args(8, DEVICE)
    assert isinstance(logits, torch.Tensor) and isinstance(bias, torch.Tensor)
    # (A hundred values of one binade, each once in a row: no ties to break.)
    row = ((128 + logits.argsort(-1)) * 2.0**24).to(torch.bfloat16)
    none = torch.zeros_like(bias, dtype=torch.bfloat16)
    args = row, none, ids, row[:, :8].clone(), 2**31 + 129, 2.0**-31
    _check(shifted, args, "replicated")
