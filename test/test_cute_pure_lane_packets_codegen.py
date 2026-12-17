from __future__ import annotations

import ast
from functools import lru_cache
import operator
import re
import struct
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import affine_vector_io
from helion._compiler.cute.autotune.heuristics.cute import CutePointwiseVecHeuristic
from helion._compiler.rng_utils import philox_rand_ref
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

_examples_low_mem_dropout = import_example("low_mem_dropout")
low_mem_dropout = _examples_low_mem_dropout.low_mem_dropout
low_mem_dropout_bwd = _examples_low_mem_dropout.low_mem_dropout_bwd
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render]


def _config(width: int) -> helion.Config:
    return helion.Config(
        block_sizes=[128 * width],
        num_threads=[128],
        cute_vector_widths=[width],
        cute_lane_layouts=["blocked"],
        cute_cluster_n=1,
    )


@lru_cache(None)
def _capture(width: int):
    original = affine_vector_io.vectorize_affine_tile_lanes
    captured = []

    def record(body, function, constants, **options):
        before = ast.parse(ast.unparse(ast.Module(body, []))).body
        result = original(body, function, constants, **options)
        after = ast.parse(ast.unparse(ast.Module(result, []))).body
        captured.append((before, after))
        return result

    kernel = helion.kernel(
        low_mem_dropout.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_rng_stream="word0",
    )
    bound = cpu_bind(kernel, (0.25, torch.empty(513), 123))
    assert bound.config_spec.pointwise_facts
    with patch.object(affine_vector_io, "vectorize_affine_tile_lanes", record):
        source = bound.to_code(_config(width))
    assert "_helion_affine_load" in source
    assert "_cute_store_u32_vec" in source
    assert len(captured) == 1
    # Device-body optimizations can emit shared pure helpers. Execute those
    # definitions as well as the captured body, preserving the full program.
    helpers = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(decorator) == "cute.jit" for decorator in node.decorator_list
        )
    ]
    for helper in helpers:
        helper.decorator_list = []
    return *captured[0], helpers


class _F32(float):
    def __new__(cls, value):
        return float.__new__(cls, struct.unpack("f", struct.pack("f", value))[0])

    def __mul__(self, other):
        return _F32(float(self) * float(_F32(other)))

    def bitcast(self, target):
        assert target is _U32
        return _U32(struct.unpack("I", struct.pack("f", self))[0])


class _U32(int):
    mlir_type = "u32"

    def __new__(cls, value):
        return int.__new__(cls, int(value) & 0xFFFFFFFF)

    def bitcast(self, target):
        assert target is _F32
        return _F32(struct.unpack("f", struct.pack("I", self))[0])


class _Pointer:
    def __init__(self, values, accesses, offset=0):
        self.values = values
        self.accesses = accesses
        self.offset = offset

    def __add__(self, offset):
        return _Pointer(self.values, self.accesses, self.offset + int(offset))

    def load(self):
        assert 0 <= self.offset < len(self.values)
        self.accesses.append(self.offset)
        return _F32(self.values[self.offset])

    def store(self, value):
        assert 0 <= self.offset < len(self.values)
        self.accesses.append(self.offset)
        self.values[self.offset] = _F32(value)


def _execute(body, width, data, seed, probability, helpers=()):
    input_values = data.tolist()
    output_values = [float("nan")] * len(input_values)
    reads, writes = [], []
    current = [0, 0]

    def vector_load(pointer, shape):
        return [(pointer + index).load().bitcast(_U32) for index in range(shape[0][0])]

    def vector_store(pointer, values):
        for index, value in enumerate(values):
            (pointer + index).store(value.bitcast(_F32))

    def asm(args, *, asm, constraints, dtype, is_pure):
        # Execute the actual pre-fusion scalar multiplication instructions.
        # The packet pass must keep each original instruction and argument.
        assert is_pure and constraints == "=l,l" and dtype is int
        match = re.search(r"mul\.(lo|hi)\.u32 product, (\d+), operand1;", asm)
        assert match is not None
        value = (int(args[0]) & 0xFFFFFFFF) * int(match[2])
        return (value if match[1] == "lo" else value >> 32) & 0xFFFFFFFF

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            Int32=int,
            Int64=int,
            Uint32=_U32,
            Float32=_F32,
            range_constexpr=range,
            const_expr=bool,
        ),
        "cute": SimpleNamespace(
            is_static=lambda values: all(type(value) is int for value in values),
            size=lambda tensor, mode: tensor.layout.shape[mode[0]],
            arch=SimpleNamespace(
                thread_idx=lambda: (current[1], 0, 0),
                block_idx=lambda: (current[0], 0, 0),
                load=vector_load,
            ),
        ),
        "operator": operator,
        "ir": SimpleNamespace(VectorType=SimpleNamespace(get=lambda *args: args)),
        "_cute_inline_asm_elementwise": asm,
        "_cute_store_u32_vec": vector_store,
        "_BLOCK_SIZE_0": 128 * width,
    }
    function = ast.parse("def kernel(x_flat, out_flat, n, seed, p, scale): pass").body[
        0
    ]
    assert isinstance(function, ast.FunctionDef)
    function.body = body
    module = ast.fix_missing_locations(ast.Module([*helpers, function], []))
    exec(compile(module, "<actual-dropout-lane-program>", "exec"), namespace)
    inputs = SimpleNamespace(
        iterator=_Pointer(input_values, reads),
        layout=SimpleNamespace(shape=(len(input_values),), stride=(1,)),
    )
    outputs = SimpleNamespace(
        iterator=_Pointer(output_values, writes),
        layout=SimpleNamespace(shape=(len(output_values),), stride=(1,)),
    )
    for block in range((len(data) + 128 * width - 1) // (128 * width)):
        current[0] = block
        for thread in range(128):
            current[1] = thread
            namespace["kernel"](
                inputs, outputs, len(data), seed, probability, 1 / (1 - probability)
            )
    assert sorted(reads) == sorted(writes) == list(range(len(data)))
    return torch.tensor(output_values, dtype=torch.float32)


@pytest.mark.parametrize("width", (4, 8))
@pytest.mark.parametrize("length", (7, 511, 513))
@pytest.mark.parametrize("seed", (123, -1, 0x1234567812345678))
def test_actual_generated_dropout_preserves_seeded_stream(
    width: int, length: int, seed: int
):
    before, after, helpers = _capture(width)
    data = torch.arange(length, dtype=torch.float32) / 37 - 2
    probability = 0.25
    expected = torch.where(
        philox_rand_ref(seed, torch.arange(length, dtype=torch.int64)) > probability,
        data * (1 / (1 - probability)),
        0.0,
    )
    original = _execute(before, width, data, seed, probability, helpers)
    actual = _execute(after, width, data, seed, probability, helpers)
    assert torch.equal(original.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), original.view(torch.int32))


@pytest.mark.parametrize("width", (4, 8))
def test_packet_keeps_where_semantics_for_nan_infinity_and_signed_zero(width: int):
    before, after, helpers = _capture(width)
    data = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), -1.0] * 3
    )
    for probability in (0.0, 0.25, 0.6):
        expected = _execute(before, width, data, -1, probability, helpers)
        actual = _execute(after, width, data, -1, probability, helpers)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rows_through_index(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``out[cols] = x[:, 1:].expand(n, 8)``: each row of ``x`` gives one
    value, stored eight times to the row of ``out`` that ``cols`` names."""
    n = x.size(0)
    out = x.new_zeros([n, 8])
    for tile in hl.tile(n):
        value = x[tile, 1][:, None]
        out[cols[tile], :] = value.expand(value.size(0), 8)
    return out


def test_affine_vectorizer_clones_a_lane_loop_holding_packets() -> None:
    """``vectorize_affine_tile_lanes`` runs the packet vectorizer and then the
    affine one over the same body.  The first packs each row's eight stores,
    inside the tile's lane loop; the second takes that lane loop as a
    candidate and clones it through ``ast.unparse``, which reads the location
    of an assignment.  The assignment of the packets' buffer had none, and
    the render ended in ``AttributeError: 'Assign' object has no attribute
    'lineno'``.  The assignment of the packets' checks, under their mask's
    ``if``, had none either."""
    rows = 65
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, 2, generator=generator)
    cols = torch.randperm(rows, generator=generator)
    bound = cpu_bind(_rows_through_index, (x, cols))
    code = bound.to_code(
        helion.Config(block_sizes=[32], num_threads=[1, 1], cute_vector_widths=[8, 2])
    )
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    (lane_loop,) = (
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_0"
    )
    assert "_helion_affine_store = []" in ast.unparse(lane_loop)

    # The kernel as rendered, one thread per CTA.  The model's loads are
    # fp32, which holds a row index exactly.
    stored = [float("nan")] * (rows * 8)
    reads: list[int] = []
    writes: list[int] = []
    current = [0]

    def vector_store(pointer: _Pointer, words: list[_U32]) -> None:
        for index, word in enumerate(words):
            (pointer + index).store(word.bitcast(_F32))

    def tensor(values: list[float], accesses: list[int], *stride: int) -> Any:
        return SimpleNamespace(
            iterator=_Pointer(values, accesses), layout=SimpleNamespace(stride=stride)
        )

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            Boolean=bool,
            Int32=int,
            Int64=int,
            Uint32=_U32,
            Float32=_F32,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                thread_idx=lambda: (0, 0, 0), block_idx=lambda: (current[0], 0, 0)
            )
        ),
        "_cute_store_u32_vec": vector_store,
        "_BLOCK_SIZE_0": 32,
    }
    kernel.decorator_list = []
    exec(compile(ast.Module([kernel], []), "<rows-through-index>", "exec"), namespace)
    tensors = {
        "x": tensor(x.flatten().tolist(), reads, 2, 1),
        "cols": tensor(cols.tolist(), reads, 1),
        "out": tensor(stored, writes, 8, 1),
    }
    for block in range(3):
        current[0] = block
        namespace[kernel.name](*(tensors[arg.arg] for arg in kernel.args.args))
    expected = torch.empty(rows, 8)
    expected[cols] = x[:, 1:].expand(rows, 8)
    assert torch.equal(torch.tensor(stored).view(rows, 8), expected)
    assert sorted(writes) == list(range(rows * 8))


@pytest.mark.parametrize("function", (low_mem_dropout, low_mem_dropout_bwd))
def test_packet_seeds_survive_config_generation(function):
    kernel = helion.kernel(
        function.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_rng_stream="word0",
    )
    bound = cpu_bind(kernel, (0.25, torch.empty(33554432), 123))
    configs = []
    with bound.env:
        seeds = CutePointwiseVecHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert seeds is not None
        generation = ConfigGeneration(bound.config_spec)
        for width in (4, 8):
            selected = next(
                seed
                for seed in seeds
                if seed.block_sizes == [128 * width]
                and seed.num_threads == [128]
                and seed.get("cute_vector_widths") == [width]
            )
            flat, recovered = generation.canonicalize_flat(generation.flatten(selected))
            assert recovered["cute_vector_widths"] == [width]
            assert recovered["num_threads"] == [128]
            configs.append(recovered)
    for config in configs:
        assert "_helion_affine_load" in bound.to_code(config)


@pytest.mark.parametrize("backend", ("cute", "triton"))
@pytest.mark.parametrize(
    "pure,assembly",
    (
        (True, "add.f32 $0, $1, $1;"),
        (False, "add.f32 $0, $1, $1;"),
        (True, "ld.global.f32 $0, [$1];"),
    ),
)
def test_only_proved_scalar_assembly_receives_pointwise_facts(
    pure: bool, assembly: str, backend: str
):
    @helion.kernel(backend=backend, autotune_effort="none")
    def kernel(x: torch.Tensor, assembly: hl.constexpr, pure: hl.constexpr):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = hl.inline_asm_elementwise(  # pyrefly: ignore[no-matching-overload]
                assembly, "=f,f", [x[tile]], dtype=torch.float32, is_pure=pure, pack=1
            )
        return out

    bound = cpu_bind(kernel, (torch.empty(1024), assembly, pure))
    assert bool(bound.config_spec.pointwise_facts) is (
        backend == "cute" and pure and assembly.startswith("add.")
    )
