"""CuTe ``share_sincos``: one evaluation for the sine and the cosine of a value."""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion._compiler.cute.share_sincos import share_sincos
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_CONFIG = helion.Config(block_sizes=[256], num_threads=[64])


@helion.kernel(static_shapes=True)
def _together(x: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        angle = x[i]
        s[i] = torch.sin(angle)
        c[i] = torch.cos(angle)


@helion.kernel(static_shapes=True, fast_math=True)
def _together_fast(x: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        angle = x[i]
        s[i] = torch.sin(angle)
        c[i] = torch.cos(angle)


# The same functions of two values, which nothing says are equal.
@helion.kernel(static_shapes=True)
def _apart(x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        s[i] = torch.sin(x[i])
        c[i] = torch.cos(y[i])


@helion.kernel(static_shapes=True, fast_math=True)
def _apart_fast(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, c: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        s[i] = torch.sin(x[i])
        c[i] = torch.cos(y[i])


def _calls(source: str) -> tuple[int, int, int]:
    names = [
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]
    return tuple(
        names.count(name)
        for name in ("cute.math.sincos", "cute.math.sin", "cute.math.cos")
    )


def _imports(source: str) -> set[str]:
    return {
        ast.unparse(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }


def _pair(arguments: str) -> str:
    """``s`` and ``c`` of a scalar in one call, and of a register tensor in two."""
    value = arguments.split(",")[0]
    return (
        f"s, c = cute.math.sincos({arguments}) "
        f"if cutlass.Numeric.__instancecheck__({value}) "
        f"else (cute.math.sin({arguments}), cute.math.cos({arguments}))"
    )


def _rewritten(source: str) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    share_sincos(body)
    return ast.unparse(ast.Module(body, []))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            """
            s = cute.math.sin(x)
            y = s * r
            c = cute.math.cos(x)
            """,
            f"""
            {_pair("x")}
            y = s * r
            """,
            id="sine_first",
        ),
        pytest.param(
            """
            c = cute.math.cos(x, fastmath=True)
            s = cute.math.sin(x, fastmath=True)
            """,
            _pair("x, fastmath=True"),
            id="cosine_first",
        ),
        pytest.param(
            """
            a = cutlass.Float32(x)
            s = cute.math.sin(a)
            b = cutlass.Float32(x)
            c = cute.math.cos(b)
            """,
            f"""
            a = cutlass.Float32(x)
            {_pair("a")}
            b = cutlass.Float32(x)
            """,
            id="two_casts_of_one_value",
        ),
        pytest.param(
            """
            for lane in range(4):
                s = cute.math.sin(x)
                if s > 0:
                    t = s
                c = cute.math.cos(x)
            """,
            f"""
            for lane in range(4):
                {_pair("x")}
                if s > 0:
                    t = s
            """,
            id="in_a_loop",
        ),
    ],
)
def test_the_pair_becomes_one_call(source: str, expected: str) -> None:
    assert _rewritten(source) == textwrap.dedent(expected).strip()


def test_the_call_reads_no_builtin() -> None:
    # A kernel or a parameter may have the name of a builtin and take its place.
    tree = ast.parse(_rewritten("s = cute.math.sin(x)\nc = cute.math.cos(x)"))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert names == {"s", "c", "x", "cute", "cutlass"}


@pytest.mark.parametrize(
    "between",
    [
        pytest.param("x = x + 1", id="writes_the_argument"),
        pytest.param("for x in range(2):\n    pass", id="loop_writes_the_argument"),
        pytest.param("y = c", id="reads_the_second_name"),
        pytest.param("if y > 0:\n    c = y", id="writes_the_second_name"),
        pytest.param("if y > 0:\n    break", id="leaves_the_loop"),
    ],
)
def test_a_statement_between_the_calls_keeps_them_apart(between: str) -> None:
    source = f"s = cute.math.sin(x)\n{between}\nc = cute.math.cos(x)"
    body = ast.parse(f"while True:\n{textwrap.indent(source, '    ')}").body
    before = ast.unparse(ast.Module(body, []))
    share_sincos(body)
    assert ast.unparse(ast.Module(body, [])) == before


def test_a_target_without_store_context_writes_the_argument() -> None:
    body = ast.parse("s = cute.math.sin(x)\nx = x + 1\nc = cute.math.cos(x)").body
    rebinding = body[1]
    assert isinstance(rebinding, ast.Assign)
    rebinding.targets = [ast.Name("x", ast.Load())]
    share_sincos(body)
    assert _calls(ast.unparse(ast.Module(body, []))) == (0, 1, 1)


@pytest.mark.parametrize(
    "source",
    [
        "s = cute.math.sin(x)\nc = cute.math.cos(y)",
        "s = cute.math.sin(x)\nc = cute.math.cos(x, fastmath=True)",
        "s = cute.math.sin(x)\ns = cute.math.cos(x)",
        "x = cute.math.sin(x)\nc = cute.math.cos(x)",
        "s = cute.math.sin(x)\nif y > 0:\n    c = cute.math.cos(x)",
        "s = cute.math.sin(x, approx=True)\nc = cute.math.cos(x, approx=True)",
        "s = cute.math.sin(x, fastmath=y)\nc = cute.math.cos(x, fastmath=y)",
        "s = cute.math.sin(x[0])\nc = cute.math.cos(x[0])",
    ],
)
def test_calls_that_stay_apart(source: str) -> None:
    assert _rewritten(source) == source


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64], ids=str
)
def test_kernels_evaluate_the_pair_once(dtype: torch.dtype) -> None:
    x = torch.empty(1024, dtype=dtype)
    source = cpu_bind(_together, (x, x.clone(), x.clone())).to_code(_CONFIG)
    assert _calls(source) == (1, 1, 1)
    other = cpu_bind(_apart, (x, x.clone(), x.clone(), x.clone())).to_code(_CONFIG)
    assert _calls(other) == (0, 1, 1)
    # A standalone export refuses an import from Helion that it does not know.
    assert _imports(source) == _imports(other)


def _integer(dtype: torch.dtype) -> torch.dtype:
    return {2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize]


def _angles(dtype: torch.dtype) -> torch.Tensor:
    """Every bit pattern of a 2-byte dtype; of the others random patterns, the
    ends of the range and the neighbours of the first multiples of pi / 4."""
    integer = _integer(dtype)
    info = torch.iinfo(integer)
    if dtype.itemsize == 2:
        return torch.arange(info.min, info.max + 1, dtype=integer, device=DEVICE).view(
            dtype
        )
    generator = torch.Generator(DEVICE).manual_seed(0)
    patterns = torch.randint(
        info.min,
        info.max,
        (1 << 20,),
        dtype=integer,
        device=DEVICE,
        generator=generator,
    ).view(dtype)
    turns = torch.arange(-4096, 4096, dtype=dtype, device=DEVICE) * (torch.pi / 4)
    ends = torch.tensor(
        [0.0, -0.0, torch.inf, -torch.inf, torch.nan, 105614.0, 105615.0, 105616.0],
        dtype=dtype,
        device=DEVICE,
    )
    up, down = (torch.nextafter(turns, turns + step) for step in (1, -1))
    return torch.cat([ends, turns, up, down, patterns])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dtype", "fast_math"),
    [
        (torch.float32, False),
        (torch.float32, True),
        (torch.bfloat16, False),
        (torch.float16, False),
        (torch.float64, False),
    ],
    ids=str,
)
def test_the_pair_has_the_bits_of_the_two_calls(
    dtype: torch.dtype, fast_math: bool
) -> None:
    x = _angles(dtype)
    s, c, sine, cosine = (torch.empty_like(x) for _ in range(4))
    together, apart = (
        (_together_fast, _apart_fast) if fast_math else (_together, _apart)
    )
    together.bind((x, s, c)).compile_config(_CONFIG)(x, s, c)
    y = x.clone()
    apart.bind((x, y, sine, cosine)).compile_config(_CONFIG)(x, y, sine, cosine)
    integer = _integer(dtype)
    for got, want in ((s, sine), (c, cosine)):
        assert torch.equal(got.view(integer), want.view(integer))
    if not fast_math and dtype != torch.float64:
        torch.testing.assert_close(s, torch.sin(x), equal_nan=True)
        torch.testing.assert_close(c, torch.cos(x), equal_nan=True)
