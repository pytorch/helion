"""``torch.argmax`` and ``torch.argmin`` in Triton's CPU interpreter.

The Triton backend's argreduces call Inductor's helpers, through Helion's
wrappers (``helion_triton_helpers.max_with_index`` and the others), which
are Inductor's helpers when compiled.  The interpreter ran two of the
helpers' operations otherwise than compiled Triton.  It holds a bfloat16
element as its 16-bit storage word, and the helpers compared the words as
unsigned integers: a persistent argreduce put the negative numbers in
reverse order and above the positive ones and the padded lanes' -inf above
every number, and the update of a rolled one tested the loaded words for
NaN.  And it evaluated the rolled update's ``not b_isnan`` as Python's
``not`` of the whole block, which is False, so that a NaN that a lane held
gave way to the next number of that lane.  The rows below gave other
indices than eager's there, in bfloat16 persistent and rolled, and in every
float dtype rolled.  The wrappers compare a bfloat16, fp32 or float64
value by a key made with integer operations, since the interpreter
compares floats through numpy, which takes a subnormal for a zero on a host
that flushes denormals (float64's subnormals too): the indices are eager's
in both of the host's modes.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import functools
import math
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(not triton_is_available(), reason="Triton is required"),
    # The kernel names its backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("executes generated code, which ref mode does not make"),
]


def first_max_and_min(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    high = torch.empty([m], dtype=torch.int64, device=x.device)
    low = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        high[rows] = torch.argmax(x[rows, :], -1)
        low[rows] = torch.argmin(x[rows, :], -1)
    return high, low


def _rows(dtype: torch.dtype) -> torch.Tensor:
    """Rows of 12 elements: 16 lanes, four of them padded, and in chunks of
    8 a chunk and a masked tail, so that lane 0 meets element 8 and lane 4
    meets a padded lane."""
    nan = float("nan")
    # The dtype's smallest subnormal (bfloat16 0x0001), and 3 and 4 times it.
    tiny = torch.finfo(dtype).smallest_normal * torch.finfo(dtype).eps
    rows = [
        [nan] + [1.0] * 11,  # a NaN that a lane holds meets a number
        [1.0] * 4 + [nan] + [1.0] * 7,  # it meets a padded lane
        [1.0, nan, 2.0, nan] * 3,  # it meets a later NaN
        [-1.0, -2.0, -3.0, -4.0] * 3,
        [1.0, 2.0, 3.0, 4.0] * 3,
        [3 * tiny, 4 * tiny, -3 * tiny, -4 * tiny] * 3,
        [0.0, tiny, -0.0, -tiny] * 3,
    ]
    return torch.tensor(rows, dtype=torch.float64).to(dtype)


@functools.cache
def _bound(dtype: torch.dtype) -> BoundKernel:
    return bind_on_cpu("triton", first_max_and_min, (_rows(dtype),))


def _interpreted_in_both_modes(
    code: str, args: tuple[object, ...], tmp_path: Path
) -> list[object]:
    """What ``code`` computes in Triton's interpreter without and with the
    host flushing denormals, the second None where the host cannot change
    its mode (which belongs to a thread: a worker's ends with it)."""

    def run(flush: bool) -> object:
        if not torch.set_flush_denormal(flush) and flush:
            return None
        with pytest.MonkeyPatch.context() as local:
            return run_on_cpu("triton", code, args, tmp_path / str(flush), local)

    for flush in (False, True):
        (tmp_path / str(flush)).mkdir()
    with ThreadPoolExecutor(max_workers=1) as worker:
        return [worker.submit(run, flush).result() for flush in (False, True)]


@pytest.mark.parametrize("reduction_loop", [None, 8])
@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16], ids=str
)
def test_indices_match_eager(
    dtype: torch.dtype,
    reduction_loop: int | None,
    cpu_codegen: None,
    tmp_path: Path,
) -> None:
    x = _rows(dtype)
    bound = _bound(dtype)
    config = bound.config_spec.default_config().config
    code = bound.to_code(
        helion.Config(**{**config, "reduction_loops": [reduction_loop]})
    )
    assert ("for roffset_" in code) == (reduction_loop is not None), code
    assert "helion_triton_helpers." in code
    expected = [torch.argmax(x, -1).tolist(), torch.argmin(x, -1).tolist()]
    for result in _interpreted_in_both_modes(code, (x,), tmp_path):
        if result is not None:
            assert [indices.tolist() for indices in result] == expected


def helion_triton_helpers(x: torch.Tensor) -> torch.Tensor:
    """An argmax in a kernel named after Helion's helpers' import."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        out[rows] = torch.argmax(x[rows, :], -1)
    return out


def triton_helpers(x: torch.Tensor) -> torch.Tensor:
    """An argmax in a kernel named after Inductor's helpers' import."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        out[rows] = torch.argmax(x[rows, :], -1)
    return out


def argmax_after_a_snippet(x: torch.Tensor) -> torch.Tensor:
    """An argmax of the result of an ``hl.inline_triton`` snippet."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton("{0}", args=(x[rows, :],), output_like=x[rows, :])
        out[rows] = torch.argmax(row, -1)
    return out


def argmax_after_a_snippet_binding_the_name(x: torch.Tensor) -> torch.Tensor:
    """The same, of a snippet that binds ``helion_triton_helpers``."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton(
            "helion_triton_helpers = {0}\nhelion_triton_helpers",
            args=(x[rows, :],),
            output_like=x[rows, :],
        )
        out[rows] = torch.argmax(row, -1)
    return out


def argmax_after_a_snippet_building_the_name(x: torch.Tensor) -> torch.Tensor:
    """The same, of a snippet whose fields build ``helion_triton_helpers``
    (precision 0 of a device name is empty)."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton(
            "helion{0:.0}_triton_helpers = {0}\nhelion{0:.0}_triton_helpers",
            args=(x[rows, :],),
            output_like=x[rows, :],
        )
        out[rows] = torch.argmax(row, -1)
    return out


def argmax_after_a_snippet_with_a_fullwidth_brace(x: torch.Tensor) -> torch.Tensor:
    """An identity snippet whose comment holds a fullwidth brace, which
    NFKC maps to "}" (no field of ``str.format``)."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton(
            "{0}  # \uff5d", args=(x[rows, :],), output_like=x[rows, :]
        )
        out[rows] = torch.argmax(row, -1)
    return out


def argmax_after_an_identity_snippet(x: torch.Tensor) -> torch.Tensor:
    """An argmax of the result of a snippet with a conversion, which could
    build part of a name: ``"{0!s}"``."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton("{0!s}", args=(x[rows, :],), output_like=x[rows, :])
        out[rows] = torch.argmax(row, -1)
    return out


def argmax_after_a_snippet_building_a_copys_name(x: torch.Tensor) -> torch.Tensor:
    """The same, of a snippet whose formatted code binds the name that the
    copy of ``max_with_index`` is reserved (precision 0 of a device name is
    empty), which is known only once the snippet is formatted."""
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        row = hl.inline_triton(
            "_helion_argreduce_max{0:.0}_with_index = {0}\n"
            "_helion_argreduce_max{0:.0}_with_index",
            args=(x[rows, :],),
            output_like=x[rows, :],
        )
        out[rows] = torch.argmax(row, -1)
    return out


# Inductor's own helper, not Helion's wrapper (``helion_triton_helpers.``).
_INDUCTORS = re.compile(r"(?<![\w.])triton_helpers\.\w+_with_index\(")


@pytest.mark.parametrize(
    ("fn", "helper"),
    [
        (helion_triton_helpers, "_helion_argreduce_max_with_index"),
        (triton_helpers, "helion_triton_helpers.max_with_index"),
        (argmax_after_a_snippet, "helion_triton_helpers.max_with_index"),
        (argmax_after_an_identity_snippet, "_helion_argreduce_max_with_index"),
        (argmax_after_a_snippet_binding_the_name, "_helion_argreduce_max_with_index"),
        (
            argmax_after_a_snippet_building_the_name,
            "_helion_argreduce_max_with_index",
        ),
        (
            argmax_after_a_snippet_building_a_copys_name,
            "_helion_argreduce_max_with_index_",
        ),
        (
            argmax_after_a_snippet_with_a_fullwidth_brace,
            "helion_triton_helpers.max_with_index",
        ),
    ],
    ids=[
        "named_helion_triton_helpers",
        "named_triton_helpers",
        "inline_triton",
        "inline_triton_with_a_conversion",
        "inline_triton_binding_the_name",
        "inline_triton_building_the_name",
        "inline_triton_building_a_copys_name",
        "inline_triton_with_a_fullwidth_brace",
    ],
)
def test_where_the_name_can_be_another_binding_the_kernel_calls_copies(
    fn: Callable[[torch.Tensor], torch.Tensor],
    helper: str,
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel named ``helion_triton_helpers`` defines its host function
    under that name, which would replace the import, and a snippet can bind
    it: their persistent argmax calls copies of Helion's wrappers in the
    kernel's module (``_copied_argreduce_helpers``), under names reserved
    against the snippets' (a copy whose name a formatted snippet binds is
    renamed, its calls with it).  Other kernels with a snippet, and one
    named ``triton_helpers``, call Helion's wrappers.  Of bfloat16 rows,
    which Inductor's helpers compare as storage words in the interpreter,
    each gives eager's indices."""
    x = torch.tensor([[-1.0, -2.0, -3.0, -4.0] * 4, [1.0, 2.0, 3.0, 4.0] * 4] * 4)
    x = x.to(torch.bfloat16)
    bound = bind_on_cpu("triton", fn, (x,))
    code = bound.to_code(bound.config_spec.default_config())
    assert re.search(rf"(?<![\w.]){re.escape(helper)}\(", code), code
    assert not _INDUCTORS.search(code), code
    got = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    assert got.tolist() == torch.argmax(x, -1).tolist()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_the_copies_run_rolled_compile_and_export(
    dtype: torch.dtype,
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copies of the rolled update keep a NaN that a lane holds (rows of
    12 in chunks of 8), give eager's indices of bfloat16 rows, compile with
    their branch for the interpreter pruned, and import nothing from Helion,
    so that a Helion-free export of the kernel runs as well."""
    x = _rows(dtype)
    bound = bind_on_cpu("triton", argmax_after_an_identity_snippet, (x,))
    config = helion.Config(
        **{**bound.config_spec.default_config().config, "reduction_loops": [8]}
    )
    code = bound.to_code(config)
    exported = bound.to_code(
        config, options=helion.OutputCodeOptions(allow_helion_deps=False)
    )
    assert "for roffset_" in code
    assert "= _helion_argreduce_maximum_with_index(" in code
    assert "_helion_argreduce_max_with_index(" in code
    assert not _INDUCTORS.search(code)
    assert not any(
        isinstance(node, ast.Import)
        and any(alias.name.split(".")[0] == "helion" for alias in node.names)
        or isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] == "helion"
        for node in ast.walk(ast.parse(exported))
    )
    expected = torch.argmax(x, -1).tolist()
    for name, source in (("code", code), ("exported", exported)):
        (tmp_path / name).mkdir()
        got = run_on_cpu("triton", source, (x,), tmp_path / name, monkeypatch)
        assert got.tolist() == expected, name
    # TileIR's Triton, which this test also runs under, compiles otherwise.
    if _get_backend() != "tileir" and compiles_for_nvidia((9, 0)):
        compile_ttgir(code, (x,), tmp_path / "compiled.py", capability=(9, 0))


def test_the_copies_read_no_name_that_a_kernel_can_take(
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel named like a builtin keeps its public name. The copies read
    no builtin that the kernel can take (their test for an interpreter
    tensor is ``interpreter_hasattr``'s, which reserves another name where
    ``hasattr`` is taken), so the persistent argmax of a kernel named
    ``float``, of rows without padded lanes, runs as it ran with Inductor's
    helpers."""

    def float(x: torch.Tensor) -> torch.Tensor:  # noqa: A001 - the kernel's name
        m, _ = x.size()
        out = torch.empty([m], dtype=torch.int64, device=x.device)
        for rows in hl.tile(m):
            row = hl.inline_triton("{0!s}", args=(x[rows, :],), output_like=x[rows, :])
            out[rows] = torch.argmax(row, -1)
        return out

    x = torch.tensor([[-1.0, -2.0, -3.0, -4.0] * 4, [1.0, 2.0, 3.0, 4.0] * 4] * 4)
    bound = bind_on_cpu("triton", float, (x,))
    code = bound.to_code(bound.config_spec.default_config())
    assert "\ndef float(x" in code
    assert "_helion_argreduce_max_with_index(" in code
    got = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    assert got.tolist() == torch.argmax(x, -1).tolist()


def test_rolled_argmax_named_like_the_device_helpers(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _rows(torch.float32)
    bound = bind_on_cpu("triton", helion_triton_helpers, (x,))
    config = helion.Config(
        **{**bound.config_spec.default_config().config, "reduction_loops": [8]}
    )
    for deps in (True, False):
        code = bound.to_code(
            config, options=helion.OutputCodeOptions(allow_helion_deps=deps)
        )
        assert "helion_triton_helpers.integer_full(" in code
        directory = tmp_path / str(deps)
        directory.mkdir()
        got = run_on_cpu("triton", code, (x,), directory, monkeypatch)
        assert got.tolist() == torch.argmax(x, -1).tolist()


def test_reduction_identity_reads_builtin_float(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def float(x: torch.Tensor) -> torch.Tensor:  # noqa: A001
        m, n = x.size()
        out = torch.empty([m], dtype=x.dtype, device=x.device)
        for rows in hl.tile(m):
            acc = hl.full([rows], -math.inf, dtype=x.dtype)
            for cols in hl.tile(n):
                acc = torch.maximum(acc, x[rows, cols].amax(-1))
            out[rows] = acc
        return out

    x = -torch.arange(96, dtype=torch.float32).view(8, 12)
    bound = bind_on_cpu("triton", float, (x,))
    code = bound.to_code(helion.Config(block_sizes=[4, 8]))
    assert "float('-inf')" in code
    got = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    torch.testing.assert_close(got, x.amax(-1))
