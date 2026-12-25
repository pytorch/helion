"""Register-MMA programs under a grid root, with a vector state read from memory."""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import cute_fast_weights
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_fast_weights import CHUNK
from helion._testing.cute_fast_weights import fast_weights
from helion._testing.cute_fast_weights import fast_weights_operands
from helion._testing.cute_fast_weights import fast_weights_reference
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")
STEPS = 8 * CHUNK
STEPPED = ("hl.grid([batch, heads])", "hl.grid([1, 0], [batch, heads], step=[1, 2])")
# What the stepped grid visits of two batches.
VISITED = {"heads": slice(0, None, 2), "batches": slice(1, None)}


def _seeds(bound: BoundKernel) -> dict[str, helion.Config]:
    """The first seed of each mode of the family."""
    found: dict[str, helion.Config] = {}
    generation = bound.config_spec.create_config_generation()
    for _, config in generation.seed_flat_config_pairs():
        found.setdefault(str(config.config["cute_mma_dag"]), config)
    found.pop("off", None)
    return found


def _variant(directory: Path, old: str, new: str) -> helion.Kernel:
    """``fast_weights`` with ``new`` where its source has ``old``."""
    source = Path(cute_fast_weights.__file__).read_text()
    assert source.count(old) == 1
    path = directory / f"fast_weights_{len(list(directory.iterdir()))}.py"
    path.write_text(source.replace(old, new))
    return load_generated_module(path).fast_weights


def _device_code(bound: BoundKernel, config: helion.Config) -> str:
    source = bound.to_code(config)
    start = source.index("@cute.kernel")
    code = source[start : source.index("\ndef fast_weights(", start)]
    return "\n".join(line for line in code.split("\n") if "# src[" not in line)


def test_a_grid_root_renders_as_tiles_of_one_element(tmp_path: Path) -> None:
    args = fast_weights_operands(torch.bfloat16, 64, 64, CPU, STEPS)
    tiles = _variant(
        tmp_path,
        "for b, h in hl.grid([batch, heads]):",
        "for tb, th in hl.tile([batch, heads], block_size=[1, 1]):\n"
        "        b, h = tb.begin, th.begin",
    )
    bound, tiled = cpu_bind(fast_weights, args), cpu_bind(tiles, args)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None
    assert [axis.kind for axis in facts.axes].count("lead") == 2
    seeds, tiled_seeds = _seeds(bound), _seeds(tiled)
    assert set(seeds) == {"warp", "tcgen05"}
    for mode, config in seeds.items():
        assert _device_code(bound, config) == _device_code(tiled, tiled_seeds[mode])


def test_a_vector_state_starts_from_memory_and_is_stored_in_16_bits() -> None:
    args = fast_weights_operands(torch.bfloat16, 64, 64, CPU, STEPS)
    bound = cpu_bind(fast_weights, args)
    seeds = _seeds(bound)
    assert set(seeds) == {"warp", "tcgen05"}
    for mode, config in seeds.items():
        entry, loop = _device_code(bound, config).split("for md_i in", 1)
        # The bias is read ahead of the loop, and stored in every trip.
        (base,) = re.findall(r"(\w+) = bias\.iterator", entry)
        names = "|".join([base, *re.findall(rf"(\w+) = {base}\b", entry)])
        assert re.search(rf"\bldg_f32\((?:{names})\b", entry), mode
        assert not re.search(rf"\b(?:bias\.iterator|{names})\b", loop), mode
        assert "_helion_mma_dag.stg_bf16(" in loop, mode


def test_a_stepped_grid_counts_its_programs_and_prefetches_no_tile(
    tmp_path: Path,
) -> None:
    args = fast_weights_operands(torch.bfloat16, 64, 64, CPU, STEPS)
    empty = "hl.grid([batch, heads], step=[1, -1])"
    # Two batches of three heads: all six, heads 0 and 2 of the second batch, none.
    for kernel, programs in (
        (fast_weights, 6),
        (_variant(tmp_path, *STEPPED), 2),
        (_variant(tmp_path, STEPPED[0], empty), 0),
    ):
        bound = cpu_bind(kernel, args)
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None
        assert facts.grid_blocks == programs
        seed = _seeds(bound)["tcgen05"].config
        config = helion.Config.from_dict(seed | {"cute_mma_dag_persistent": 1})
        # A persistent launch computes the next tile without a begin or a step.
        assert ("md_npid" in bound.to_code(config)) == (programs == 6)


@helion.kernel(static_shapes=True)
def _scales_by_the_id_of_an_axis(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, block: int
) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(0)], dtype=torch.float32, device=x.device)
    block = hl.specialize(block)
    for rows, columns in hl.tile(out.shape):
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for i, j in hl.tile([128, 128], block_size=[64, block]):
            acc = acc + scale[i.id] * hl.dot(x[rows, i], y[columns, i].T)
            acc = acc + hl.dot(x[rows, j], y[columns, j].T)
        out[rows, columns] = acc
    return out


@helion.kernel(static_shapes=True)
def _scales_by_the_begin_of_an_axis(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, block: int
) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(0)], dtype=torch.float32, device=x.device)
    block = hl.specialize(block)
    for rows, columns in hl.tile(out.shape):
        acc = hl.zeros([rows, columns], dtype=torch.float32)
        for i, j in hl.tile([128, 128], block_size=[64, block]):
            acc = acc + scale[i.begin] * hl.dot(x[rows, i], y[columns, i].T)
            acc = acc + hl.dot(x[rows, j], y[columns, j].T)
        out[rows, columns] = acc
    return out


@helion.kernel(static_shapes=True)
def _stores_rows_less_columns(
    k: torch.Tensor, v: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([k.size(0), k.size(2)], dtype=k.dtype, device=k.device)
    for b in hl.grid(k.size(0)):
        w = weight[b, :, :]
        for rows in hl.tile(k.size(1), block_size=CHUNK):
            w = w + hl.dot(k[b, rows, :].T, v[b, rows, :], out_dtype=torch.float32)
        out[b, :] = w.sum(-1).to(k.dtype) - w.sum(-2).to(k.dtype)
    return out


@helion.kernel(static_shapes=True)
def _scales_a_vector_by_a_scalar_state(
    k: torch.Tensor,
    v: torch.Tensor,
    weight: torch.Tensor,
    first: torch.Tensor,
    rate: torch.Tensor,
) -> torch.Tensor:
    last = torch.empty_like(weight)
    for b in hl.grid(k.size(0)):
        w, decay = weight[b, :, :], first[b]
        for rows in hl.tile(k.size(1), block_size=CHUNK):
            key = k[b, rows, :]
            guess = hl.dot(key, w.to(k.dtype), out_dtype=torch.float32)
            error = guess - v[b, rows, :].float() + (rate[b, rows] * decay)[:, None]
            w = w - hl.dot(key.T, error.to(k.dtype), out_dtype=torch.float32)
            decay = decay * 0.5
        last[b, :, :] = w
    return last


def test_forms_that_stay_with_the_ordinary_lowering(tmp_path: Path) -> None:
    x, k = torch.empty(128, 128, dtype=torch.bfloat16), torch.empty(2, 256, 64)
    w, k = torch.empty(2, 64, 64), k.to(torch.bfloat16)
    cases = [
        # A loop over two axes has one iteration index for both.
        (_scales_by_the_id_of_an_axis, (x, x.clone(), torch.empty(128), 64)),
        (_scales_by_the_begin_of_an_axis, (x, x.clone(), torch.empty(128), 64)),
        # The registers of a row vector and of a column vector differ.
        (_stores_rows_less_columns, (k, k.clone(), w)),
        # No vector says which lanes hold the element of a loaded one.
        (
            _scales_a_vector_by_a_scalar_state,
            (k, k.clone(), w, torch.empty(2), torch.empty(2, 256)),
        ),
        # The bias is read where the loop starts, not where the kernel does, so
        # nothing may write it in between.
        (
            _variant(
                tmp_path,
                "torch.empty_like(weight), torch.empty_like(bias)",
                "torch.empty_like(weight), bias",
            ),
            fast_weights_operands(torch.bfloat16, 64, 64, CPU, STEPS),
        ),
    ]
    for kernel, args in cases:
        facts = cpu_bind(kernel, args).config_spec.cute_mma_dag_facts
        assert facts is None, kernel.name


def _assert_states(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    heads: slice = slice(None),
    batches: slice = slice(None),
    *,
    modes: tuple[str, ...] = ("warp", "tcgen05"),
    rounds: bool = False,
    exact: bool = False,
    **changes: object,
) -> None:
    """The first seed of each of the ``modes`` (tcgen05: on a device that has it), with
    ``changes``, computes the states of the given batches and heads."""
    want = fast_weights_reference(*args, rounds=rounds)
    bound = kernel.bind(args)
    seeds = _seeds(bound)
    for mode in modes:
        if mode == "tcgen05" and torch.cuda.get_device_capability()[0] != 10:
            continue
        config = helion.Config.from_dict(seeds[mode].config | changes)
        got = bound.compile_config(config, allow_print=False)(*args)
        for position, (have, expected) in enumerate(zip(got, want, strict=True)):
            # (The states before each chunk have a chunk axis ahead of the heads.)
            index = (batches, slice(None), heads) if position < 2 else (batches, heads)
            have, expected = have[index], expected[index]
            # The states before each chunk are stored in 16 bits, and a state that
            # goes on from there may be a step of that type off.
            narrow = rounds or have.dtype != torch.float32
            bound_on_error = 8e-3 if narrow else 3e-3
            torch.testing.assert_close(
                have,
                expected,
                rtol=0,
                atol=0
                if exact
                else bound_on_error * expected.float().abs().max().item(),
                msg=lambda m, x=mode: f"{x}: {m}",
            )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dtype", "keys", "values"),
    [(torch.bfloat16, 64, 64), (torch.float16, 64, 32), (torch.bfloat16, 32, 64)],
    ids=str,
)
def test_the_states_match_eager(dtype: torch.dtype, keys: int, values: int) -> None:
    args = fast_weights_operands(dtype, keys, values, DEVICE, STEPS)
    # (The rows of a tensor-memory product are 64 at least.)
    modes = ("warp", "tcgen05") if keys == 64 else ("warp",)
    _assert_states(fast_weights, args, modes=modes)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_state_goes_on_from_the_value_it_stored(tmp_path: Path) -> None:
    kernel = _variant(
        tmp_path,
        "biases[b, rows.id, h, :] = shift.to(k.dtype)",
        "kept = shift.to(k.dtype)\n"
        "            biases[b, rows.id, h, :] = kept\n"
        "            shift = kept.float()",
    )
    k, v, rate, *states = fast_weights_operands(torch.bfloat16, 64, 64, DEVICE, STEPS)
    _assert_states(kernel, (k, v, rate, *states), rounds=True)
    # At a rate of zero no state moves but by the rounding, which shows alone.
    _assert_states(
        kernel, (k, v, torch.zeros_like(rate), *states), rounds=True, exact=True
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_grid_root_with_a_begin_and_a_step(tmp_path: Path) -> None:
    args = fast_weights_operands(torch.bfloat16, 64, 64, DEVICE, STEPS)
    _assert_states(_variant(tmp_path, *STEPPED), args, **VISITED)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_persistent_launch_of_a_stepped_grid(tmp_path: Path) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires tcgen05")
    # More programs than CTAs, so that one of them runs several.
    k, v, rate, weight, bias, chunk = fast_weights_operands(
        torch.bfloat16, 64, 32, DEVICE, 2 * CHUNK
    )
    many = [t.repeat(1, 1, 400, *[1] * (t.ndim - 3)) for t in (k, v, rate)]
    many += [t.repeat(1, 400, *[1] * (t.ndim - 2)) for t in (weight, bias)]
    for index, tensor in enumerate(many):
        # (No two heads are alike.)
        head = torch.arange(1200, device=DEVICE).view(
            [1200 if d == (2 if index < 3 else 1) else 1 for d in range(tensor.ndim)]
        )
        many[index] = (tensor * (1 - head / 4000)).to(tensor.dtype)
    _assert_states(
        _variant(tmp_path, *STEPPED),
        (*many, chunk),
        **VISITED,
        modes=("tcgen05",),
        cute_mma_dag_persistent=1,
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "stride"),
    [(_scales_by_the_id_of_an_axis, 1), (_scales_by_the_begin_of_an_axis, 64)],
    ids=["id", "begin"],
)
def test_the_tile_of_an_axis_beside_one_of_a_single_tile(
    kernel: helion.Kernel, stride: int
) -> None:
    generator = torch.Generator(DEVICE).manual_seed(0)
    x, y = (
        torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE, generator=generator)
        for _ in range(2)
    )
    scale = torch.arange(1, 129, dtype=torch.float32, device=DEVICE)
    whole = x.double() @ y.double().T
    want = sum(
        scale[trip * stride].double()
        * (x[:, trip * 64 :][:, :64].double() @ y[:, trip * 64 :][:, :64].double().T)
        + whole
        for trip in range(2)
    )
    bound = kernel.bind((x, y, scale, 128))
    seeds = _seeds(bound)
    blackwell = torch.cuda.get_device_capability()[0] == 10
    assert set(seeds) == ({"warp", "tcgen05"} if blackwell else {"warp"})
    for mode, config in seeds.items():
        got = bound.compile_config(config, allow_print=False)(x, y, scale, 128)
        torch.testing.assert_close(
            got.double(), want, rtol=0, atol=1e-5 * want.abs().max().item(), msg=mode
        )
