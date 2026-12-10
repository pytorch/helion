from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import helion
from helion import exc
from helion._compiler.cute.resident_sequence import _MARKER
from helion._testing import import_example
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_resident_sequence import _execute
from helion._testing.cute_resident_sequence import _indent
from helion._testing.cute_resident_sequence import _reduce
from helion._testing.cute_resident_sequence import _reference
from helion._testing.cute_resident_sequence import _rewrite
from helion._testing.cute_resident_sequence import _source

row_softmax = import_example("aot_example").row_softmax
welford = import_example("welford").welford

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "threads,groups,slots", [(32, 1, 2), (32, 4, 4), (64, 2, 2), (128, 1, 4)]
)
@pytest.mark.parametrize("tail", [0, 1, 17])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("softmax", [False, True])
def test_ordered_sequence_cpu_semantics(
    threads: int, groups: int, slots: int, tail: int, resident: bool, softmax: bool
) -> None:
    source = _source(threads=threads, slots=slots, softmax=softmax)
    original, lowered = _rewrite(
        source, threads=threads, groups=groups, slots=slots, resident=resident
    )
    assert _MARKER in ast.unparse(ast.Module(body=original, type_ignores=[]))
    assert _MARKER not in lowered
    rows = max(groups - 1, 1)
    columns = threads * slots * 2 + tail
    rng = np.random.default_rng(771)
    values = rng.normal(size=(rows, columns)).astype(np.float32)
    initial = (-0.25, 0.75) if softmax else (3.0, -0.75, 2.0)
    actual, tensor = _execute(
        lowered,
        values,
        rows=rows,
        threads=threads,
        groups=groups,
        initial=initial,
        softmax=softmax,
    )
    expected = _reference(values, threads * slots, initial, softmax=softmax)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-5)
    assert np.all(tensor.reads == (1 if resident else 2))


@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize("columns", [0, 1, 127, 128, 129])
@pytest.mark.parametrize("initial_zero", [False, True])
def test_empty_tail_and_nonfinite_sequences(
    softmax: bool, columns: int, initial_zero: bool
) -> None:
    _, lowered = _rewrite(_source(softmax=softmax))
    values = np.linspace(-3, 3, 2 * columns, dtype=np.float32).reshape(2, columns)
    if columns > 2:
        values[0, 1] = np.nan
        values[1, 2] = np.inf
    initial = (
        ((-np.inf, 0.0) if initial_zero else (-1.0, 2.0))
        if softmax
        else ((0.0, 0.0, 0.0) if initial_zero else (3.0, -1.0, 2.0))
    )
    actual, _ = _execute(
        lowered, values, rows=2, threads=32, groups=2, initial=initial, softmax=softmax
    )
    expected = _reference(values, 128, initial, softmax=softmax)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-5, equal_nan=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "store",
        "atomic",
        "unknown",
        "shadow",
        "carry",
        "undefined",
        "outer_if",
        "outer_loop",
        "asm",
        "bound_store",
        "prior_loop",
    ],
)
def test_sequence_rejects_unproved_effects_and_dependencies(mutation: str) -> None:
    source = _source()
    renames = {}
    if mutation == "store":
        source = source.replace(
            "        valid =", "        (x.iterator).store(value)\n        valid ="
        )
    elif mutation == "atomic":
        source = "cute.arch.atomic_add(x.iterator, cutlass.Float32(1))\n" + source
    elif mutation == "unknown":
        source = source.replace("centered * centered", "unmodelled(centered)")
    elif mutation == "shadow":
        source = source.replace(
            "        valid =", "        value = cutlass.Float32(4)\n        valid ="
        )
    elif mutation == "carry":
        source = source.replace(
            "        valid =", "        extra_new = mean + value\n        valid ="
        )
        renames = {"extra_new": "mean"}
    elif mutation == "undefined":
        source = source.replace("centered * centered", "centered * unavailable")
    elif mutation in {"outer_if", "outer_loop", "asm"}:
        prefix = {
            "outer_if": "if cute.arch.thread_idx()[0] < 16:\n",
            "outer_loop": "for trip in range(cute.arch.thread_idx()[0] + 1):\n",
            "asm": "if cute.arch.inline_asm('mov.u32 $0, %tid.x;', has_side_effects=False):\n",
        }[mutation]
        source = prefix + _indent(source)
    elif mutation == "bound_store":
        source = (
            "width = cutlass.Int32(metadata.iterator.load())\n"
            + source
            + "metadata.iterator.store(cutlass.Int32(0))\n"
        )
    elif mutation == "prior_loop":
        source = source.replace(
            "for offset in",
            "for warmup in range(1):\n    previous = cutlass.Float32(cute.arch.thread_idx()[0])\nfor offset in",
        )
        renames = {"previous": "mean"}
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(source, extra_renames=renames)


def test_sequence_requires_disjoint_written_storage() -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source(), disjoint=False)


@pytest.mark.parametrize(
    "extra",
    [
        "out.append(cutlass.Float32(1))",
        "unmodelled = x[0, 0]",
        "out[0, 0] = cutlass.Float32(1)",
    ],
)
def test_sequence_rejects_unmodelled_memory_effects(extra: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source() + extra + "\n")


@pytest.mark.parametrize(
    "extra",
    [
        "unhinted_u8 = cute.arch.load(x.iterator, cutlass.Uint8)",
        "unhinted_u32 = cute.arch.load(x.iterator, cutlass.Uint32)",
        "wrong_dtype = cute.arch.load(x.iterator, cutlass.Float64, cop='cs')",
        "bad_l2_kw = cute.arch.load(x.iterator, cutlass.Float32, level2_eviction_priority='evict_last')",
        "bad_cop = cute.arch.load(x.iterator, cutlass.Float32, cop='cv')",
        "bad_val = cute.arch.load(x.iterator, cutlass.Float32, cop=1)",
        "scalar_v = cute.arch.load(x.iterator, cutlass.Float32, cop='cs')\nbad_sub = scalar_v[0]",
    ],
)
def test_sequence_rejects_invalid_scalar_arch_loads(extra: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source() + extra + "\n")


def test_sequence_rejects_excessive_reduction_graph() -> None:
    source = _source().replace(
        "        valid =",
        "".join(f"        extra{i} = {_reduce('value')}\n" for i in range(17))
        + "        valid =",
    )
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(source)


def test_sequence_keeps_vector_load_and_loop_metadata() -> None:
    _, source = _rewrite(_source(vector=4), vector=4)
    assert source.count("cute.arch.load(") == 1
    assert "sequence_values" in source
    assert "cutlass.range_constexpr(4)" in source


@pytest.mark.parametrize("kind", ["welford", "softmax"])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("online_rewrite", [False, True])
def test_unchanged_examples_emit_logical_reduction_phases(
    kind: str,
    static: bool,
    dtype: torch.dtype,
    online_rewrite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    row_softmax = import_example("aot_example").row_softmax
    welford = import_example("welford").welford

    from helion._testing.cute_codegen import cpu_bind

    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "0" if online_rewrite else "1")
    function = welford.fn if kind == "welford" else row_softmax.fn
    kernel = helion.kernel(
        function, backend="cute", static_shapes=static, autotune_effort="none"
    )
    matrix = torch.empty((17, 77), dtype=dtype)
    arguments = (
        (torch.empty(77, dtype=dtype), torch.empty(77, dtype=dtype), matrix)
        if kind == "welford"
        else (matrix,)
    )
    count = 3 if kind == "welford" else 2
    config = helion.Config(
        block_sizes=[4, *([128] * (count - 1))],
        num_threads=[4, *([32] * (count - 1))],
        cute_vector_widths=[1, *([1] * (count - 1))],
        cute_lane_layouts=["blocked", *(["strided"] * (count - 1))],
        cute_reduction_sequence="resident",
        cute_cluster_n=1,
    )
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU-only test")),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(kernel, arguments)
        code = bound.to_code(config)
    assert "_helion_sequence_reduce" not in code
    assert "sequence_acc" in code
    # Preserve the original dependent-phase cache coverage with the rewrite
    # disabled. Independent dynamic max/sum sweeps have no intra-tile replay;
    # static one-trip sweeps can still use the existing sibling-loop cache.
    assert ("cute.make_rmem_tensor" in code) == (
        kind != "softmax" or not online_rewrite or static
    )
    if kind == "softmax":
        tree = ast.parse(code)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        reductions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func)
            in {"cute.arch.warp_reduction", "cute.arch.warp_reduction_sum"}
        ]
        assert sorted(ast.unparse(node.func) for node in reductions) == [
            *(["cute.arch.warp_reduction"] * (2 if online_rewrite else 1)),
            "cute.arch.warp_reduction_sum",
        ]
        for node in reductions:
            current: ast.AST = node
            while current in parents:
                current = parents[current]
                if isinstance(current, ast.For):
                    assert isinstance(current.target, ast.Name)
                    assert current.target.id.startswith("tile_offset_")


CUDA_DEVICE = "cuda"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "kind,shape,dtype,static,tile,threads,vector,schedule,nonfinite",
    [
        pytest.param(
            "welford",
            (1024, 512),
            torch.float32,
            True,
            (4, 512),
            32,
            4,
            "resident",
            False,
            id="welford-original0",
        ),
        pytest.param(
            "welford",
            (16384, 1024),
            torch.float32,
            False,
            (4, 1024),
            64,
            4,
            "resident",
            False,
            id="welford-original1",
        ),
        pytest.param(
            "welford",
            (65536, 2048),
            torch.float32,
            True,
            (4, 2048),
            32,
            4,
            "resident",
            False,
            id="welford-original2",
        ),
        pytest.param(
            "welford",
            (65536, 2048),
            torch.float32,
            True,
            (4, 2048),
            32,
            4,
            "reload",
            False,
            id="welford-original2-reload",
        ),
        pytest.param(
            "welford",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            False,
            id="welford-dynamic-tail",
        ),
        pytest.param(
            "welford",
            (129, 2057),
            torch.float32,
            True,
            (1, 512),
            128,
            1,
            "resident",
            False,
            id="welford-multiple-tiles",
        ),
        pytest.param(
            "welford",
            (17, 80),
            torch.bfloat16,
            True,
            (4, 512),
            32,
            8,
            "resident",
            False,
            id="welford-bf16-tail",
        ),
        pytest.param(
            "welford",
            (17, 256),
            torch.float16,
            False,
            (1, 512),
            64,
            4,
            "resident",
            False,
            id="welford-fp16-tail",
        ),
        pytest.param(
            "softmax",
            (256, 256),
            torch.bfloat16,
            False,
            (1, 256),
            32,
            4,
            "resident",
            False,
            id="softmax-original0",
        ),
        pytest.param(
            "softmax",
            (1024, 1024),
            torch.bfloat16,
            False,
            (1, 1024),
            128,
            4,
            "resident",
            False,
            id="softmax-original1",
        ),
        pytest.param(
            "softmax",
            (4096, 4096),
            torch.bfloat16,
            False,
            (1, 4096),
            128,
            8,
            "resident",
            False,
            id="softmax-original-large",
        ),
        pytest.param(
            "softmax",
            (128, 4096),
            torch.float16,
            True,
            (1, 4096),
            128,
            8,
            "reload",
            False,
            id="softmax-fp16-reload",
        ),
        pytest.param(
            "softmax",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            False,
            id="softmax-dynamic-tail",
        ),
        pytest.param(
            "softmax",
            (17, 513),
            torch.bfloat16,
            False,
            (1, 256),
            64,
            1,
            "resident",
            False,
            id="softmax-multiple-tiles",
        ),
        pytest.param(
            "welford",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            True,
            id="welford-nonfinite",
        ),
        pytest.param(
            "softmax",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            True,
            id="softmax-nonfinite",
        ),
    ],
)
def test_resident_sequence_original_examples_and_mutated_graphs(
    kind: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
    static: bool,
    tile: tuple[int, int],
    threads: int,
    vector: int,
    schedule: str,
    nonfinite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These original cases exercise the dependent max/sum phase cache. The
    # active online rewrite has separate sequence and bounded-cache coverage.
    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "1")
    kernel = helion.kernel(
        welford.fn if kind == "welford" else row_softmax.fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    rows, columns = shape
    args = (torch.empty(shape, dtype=dtype, device=CUDA_DEVICE),)
    if kind == "welford":
        args = (
            torch.empty(columns, dtype=dtype, device=CUDA_DEVICE),
            torch.empty(columns, dtype=dtype, device=CUDA_DEVICE),
            *args,
        )
    count = 2 if kind == "welford" else 1
    config = helion.Config(
        block_sizes=[tile[0], *([tile[1]] * count)],
        num_threads=[tile[0], *([threads] * count)],
        cute_vector_widths=[1, *([vector] * count)],
        cute_lane_layouts=["blocked", *(["strided"] * count)],
        cute_reduction_sequence=schedule,
        cute_cluster_n=1,
    )
    bound = kernel.bind(args)
    code = bound.to_code(config)
    assert "sequence_acc" in code
    assert "_helion_sequence_reduce" not in code
    if schedule == "resident":
        assert "sequence_values" in code
    if artifact_root := os.environ.get("HELION_SEQUENCE_ARTIFACT_DIR"):
        artifact = Path(artifact_root)
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "generated.py").write_text(code)
        (artifact / "config.json").write_text(
            json.dumps(dict(bound.config_spec.normalized_config(config)), indent=2)
            + "\n"
        )
    compiled = bound.compile_config(config)

    def mutate(values: tuple[torch.Tensor, ...], seed: int) -> None:
        torch.manual_seed(seed)
        for value in values:
            value.uniform_(-0.5, 0.5)
        if seed == 1802:
            values[-1].zero_()
        if nonfinite:
            values[-1][0, 0] = float("nan")
            values[-1][1, 0] = float("inf")

    def check(actual: torch.Tensor, values: tuple[torch.Tensor, ...]) -> None:
        if kind == "welford":
            weight, bias, x = values
            expected = F.layer_norm(
                x.float(), (columns,), weight.float(), bias.float(), eps=1e-5
            ).to(dtype)
        else:
            expected = torch.softmax(values[0].float(), dim=-1).to(dtype)
        # Stricter than the study's default 1e-2 relative/absolute floor;
        # do not relax this if any configuration fails correctness.
        atol = 2e-5 if dtype == torch.float32 else 1e-3
        torch.testing.assert_close(
            actual, expected, rtol=1e-2, atol=atol, equal_nan=True
        )
        if kind == "softmax":
            finite_rows = torch.isfinite(expected).all(dim=-1)
            torch.testing.assert_close(
                actual[finite_rows].float().sum(-1),
                torch.ones_like(actual[finite_rows, 0], dtype=torch.float32),
                rtol=2e-3,
                atol=2e-3,
            )

    for seed in (1801, 1802, 1803):
        mutate(args, seed)
        actual = compiled(*args)
        torch.cuda.synchronize()
        check(actual, args)
    replacements = tuple(torch.empty_like(value) for value in args)
    mutate(replacements, 1804)
    actual = compiled(*replacements)
    torch.cuda.synchronize()
    check(actual, replacements)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(*args)
    for seed in (1805, 1806, 1807):
        mutate(args, seed)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        check(captured, args)
