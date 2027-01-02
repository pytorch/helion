"""Pointwise loops that launch over tiles of all axes in the order of the memory
(``cute/memory_order_tiles.py``)."""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    POINTWISE_DEFAULT_CAPABILITIES,
)
from helion._compiler.cute.loop_launch_config import CONFIGS_KEY
from helion._compiler.cute.loop_launch_config import loop_launches_of
from helion._compiler.cute.loop_launch_config import separate_config
from helion._compiler.cute.loop_launches import _with_loop
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.loop_search import LoopSearch
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_kernel = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")


@_kernel
def _columns(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for j in hl.tile(x.size(1)):
        out[:, j] = torch.relu(x[:, j]) * y[:, j]
    return out


@_kernel
def _middle_axis(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, k in hl.tile([x.size(0), x.size(2)]):
        doubled = x[i, :, k] * 2
        out[i, :, k] = doubled + 1
    return out


@_kernel
def _last_axis_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    a, b, c = x.size()
    out = torch.empty_like(x)
    for k, i, j in hl.tile([c, a, b]):
        out[i, j, k] = x[i, j, k] + y[i, j, k]
    return out


@_kernel
def _scaled_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The subscripts leave out the axis of the columns."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i] = x[i] * scale[i, None]
    return out


@_kernel
def _doubled_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * 2
    return out


@_kernel
def _transposed(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """A row of ``x`` and all of ``shift`` beside a column of the output."""
    m, n = x.size()
    out = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for i in hl.tile(m):
        out[:, i] = x[i, :].permute(1, 0) + shift[:][:, None]
    return out


@_kernel
def _two_outputs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """In place, and the second statement reads what the first one stores."""
    for j in hl.tile(x.size(1)):
        x[:, j] = x[:, j] + 1
        y[:, j] = x[:, j] * 3
    return y


def _bind(
    kernel: helion.Kernel[Any], *shapes: tuple[int, ...], **settings: object
) -> BoundKernel[Any]:
    with gb300_target(), forbid_cuda_work():
        own = helion.kernel(
            kernel.fn,
            **{"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
            | settings,
        )
        return own._bind_isolated(tuple(map(torch.zeros, shapes)))


@pytest.mark.parametrize(
    ("kernel", "shapes", "starts", "loop"),
    [
        (
            _columns,
            ((512, 96), (512, 96)),
            True,
            [
                "for whole_0, j in hl.tile([512, 96]):",
                "out[whole_0, j] = torch.relu(x[whole_0, j]) * y[whole_0, j]",
            ],
        ),
        (
            _middle_axis,
            ((16, 300, 64),),
            True,
            [
                "for i, whole_0, k in hl.tile([16, 300, 64]):",
                "doubled = x[i, whole_0, k] * 2",
                "out[i, whole_0, k] = doubled + 1",
            ],
        ),
        (
            _last_axis_first,
            ((32, 256, 128), (32, 256, 128)),
            True,
            [
                "for i, j, k in hl.tile([32, 256, 128]):",
                "out[i, j, k] = x[i, j, k] + y[i, j, k]",
            ],
        ),
        (
            _scaled_rows,
            ((256, 1000), (256,)),
            True,
            [
                "for i, whole_0 in hl.tile([256, 1000]):",
                "out[i, whole_0] = x[i, whole_0] * scale[i, None]",
            ],
        ),
        (
            _doubled_rows,
            ((16384, 512),),
            # Packets along whole rows are as fast.
            False,
            [
                "for i, whole_0 in hl.tile([16384, 512]):",
                "out[i, whole_0] = x[i, whole_0] * 2",
            ],
        ),
        (
            _transposed,
            ((96, 512), (512,)),
            True,
            [
                "for whole_0, i in hl.tile([512, 96]):",
                "out[whole_0, i] = x[i, whole_0].permute(1, 0) + shift[whole_0][:, None]",
            ],
        ),
        (
            _two_outputs,
            ((512, 96), (512, 96)),
            True,
            [
                "for whole_0, j in hl.tile([512, 96]):",
                "x[whole_0, j] = x[whole_0, j] + 1",
                "y[whole_0, j] = x[whole_0, j] * 3",
            ],
        ),
    ],
    ids=[
        "columns",
        "middle",
        "last_first",
        "implicit",
        "rows",
        "transposed",
        "two_outputs",
    ],
)
def test_the_loop_over_tiles_of_all_axes(
    kernel: helion.Kernel[Any],
    shapes: tuple[tuple[int, ...], ...],
    starts: bool,
    loop: list[str],
) -> None:
    """It follows the memory of the first store, and is what the kernel starts from, unless
    the loop has a good default as it is written."""
    bound = _bind(kernel, *shapes)
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    (found,) = state.loops
    lines = [line.strip() for line in inspect.getsource(found.kernel.fn).splitlines()]
    first = lines.index(loop[0])
    assert lines[first : first + len(loop)] == loop
    with gb300_target(), forbid_cuda_work():
        config = bound._unsearched_default_config()
        assert (CONFIGS_KEY in config.config) == starts
        assert (f"{kernel.name}__loop_0" in bound.to_code(config)) == starts


def test_what_an_untuned_loop_keeps_its_form_for() -> None:
    """A few elements take as long as their launch, and the constants of the model are not
    those of a Hopper GPU.  A search can still take the other form."""
    hopper = cpu_bind(_columns, (torch.zeros(512, 96),) * 2, capability=(9, 0))
    for bound in (_bind(_columns, (64, 32), (64, 32)), hopper):
        assert loop_launches_of(bound.config_spec) is not None
        with bound.env, forbid_cuda_work():
            config = bound.env.backend.unsearched_default_config(bound)
        assert CONFIGS_KEY not in config.config


@pytest.mark.parametrize("searched_first", [False, True])
def test_a_refused_default_leaves_the_loop_as_written(searched_first: bool) -> None:
    """Whatever asks for the defaults first, and every time."""
    bound = _bind(_columns, (512, 96), (512, 96))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    refusal = exc.BackendUnsupported("cute", "a default")
    with (
        patch.object(state.loops[0], "to_code", side_effect=refusal),
        gb300_target(),
        forbid_cuda_work(),
    ):
        if searched_first:
            parts = bound.env.backend.separate_loops(bound)
            assert parts is not None and len(parts.defaults) == 1
        for _ in range(2):
            config = bound._unsearched_default_config()
            assert config == bound.config_spec.default_config()
            assert config.config.get(CONFIGS_KEY) is None


@_kernel
def _columns_then_maxima(x: torch.Tensor) -> torch.Tensor:
    doubled = torch.empty_like(x)
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for j in hl.tile(x.size(1)):
        doubled[:, j] = x[:, j] * 2
    hl.barrier()
    for i in hl.tile(x.size(0)):
        out[i] = doubled[i, :].amax(-1)
    return out


@_kernel
def _rows_then_maxima(x: torch.Tensor) -> torch.Tensor:
    doubled = torch.empty_like(x)
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.tile(x.size(0)):
        doubled[i, :] = x[i, :] * 2
    hl.barrier()
    for i in hl.tile(x.size(0)):
        out[i] = doubled[i, :].amax(-1)
    return out


@pytest.mark.parametrize(
    ("kernel", "shape", "other_form"),
    [
        (_columns_then_maxima, (512, 96), True),
        # As alone: a few elements, and rows whose packets are as fast.
        (_columns_then_maxima, (64, 32), False),
        (_rows_then_maxima, (16384, 512), False),
    ],
)
def test_a_loop_of_several_has_the_form_that_it_starts_from_alone(
    kernel: helion.Kernel[Any], shape: tuple[int, int], other_form: bool
) -> None:
    hopper = cpu_bind(kernel, (torch.zeros(shape),), capability=(9, 0))
    for bound, tiled in ((_bind(kernel, shape), other_form), (hopper, False)):
        state = loop_launches_of(bound.config_spec)
        assert state is not None
        doubled, maxima = (inspect.getsource(loop.kernel.fn) for loop in state.loops)
        # (The name that the rewrite gives the tile of the whole slice.)
        assert ("whole_0" in doubled) == tiled
        assert "for i in hl.tile(x.size(0)):" in maxima


def test_a_loop_of_several_whose_other_form_is_refused_stays_as_written() -> None:
    with patch(
        "helion._compiler.cute.loop_launch_config._compiles", return_value=False
    ):
        bound = _bind(_columns_then_maxima, (512, 96))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    assert "for j in hl.tile(x.size(1)):" in inspect.getsource(state.loops[0].kernel.fn)


def test_the_other_form_has_the_indentation_of_the_loop() -> None:
    source = "def f(x):\n\tn = 2\n\tfor j in tile(n):\n\t\tx[j] = 0\n\treturn x\n"
    loop = ast.parse("for i, j in tile([3, n]):\n    x[i, j] = 0").body[0]
    (definition,) = ast.parse(source).body
    assert isinstance(definition, ast.FunctionDef) and isinstance(loop, ast.For)
    found = _with_loop(source, definition.body[1], loop)
    assert ast.unparse(ast.parse(found)) == textwrap.dedent(
        """\
        def f(x):
            n = 2
            for i, j in tile([3, n]):
                x[i, j] = 0
            return x"""
    )


def test_a_config_for_the_loop_as_written_keeps_its_meaning() -> None:
    bound = _bind(_columns, (512, 96), (512, 96))
    with gb300_target(), forbid_cuda_work():
        config = bound.config_spec.default_config()
        assert config.config.get(CONFIGS_KEY) is None
        assert len(config.config["block_sizes"]) == 1
        assert "__loop_0" not in bound.to_code(config)


def test_a_search_tunes_both_forms() -> None:
    bound = _bind(_columns, (512, 96), (512, 96))
    assert bound.env.backend.default_autotuner(bound) == ("LoopSearch", {})
    with gb300_target(), forbid_cuda_work():
        search = LoopSearch(bound, (torch.zeros(512, 96), torch.zeros(512, 96)))
    tiled, written = search.configs
    assert len(tiled.config[CONFIGS_KEY]) == 1
    assert len(written.config["block_sizes"]) == 1


@_kernel
def _softmax(x: torch.Tensor) -> torch.Tensor:
    """An element depends on all of its row."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = torch.softmax(x[i, :], dim=-1)
    return out


@_kernel
def _in_place_first_row(x: torch.Tensor) -> torch.Tensor:
    """Blocks of some rows would load the first one after another block stored it."""
    for j in hl.tile(x.size(1)):
        x[:, j] = x[:, j] + x[0, j]
    return x


@_kernel
def _tile_sizes(x: torch.Tensor) -> torch.Tensor:
    """What it computes depends on the tiles."""
    out = torch.empty_like(x)
    for j in hl.tile(x.size(1)):
        out[:, j] = x[:, j] + j.block_size
    return out


@_kernel
def _one_name_for_two_axes(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """The first axis is not in any subscript, and may be empty."""
    out = torch.zeros_like(x)
    for j, j in hl.tile([count.size(0), x.size(1)]):
        out[:, j] = x[:, j] * 2
    return out


@_kernel
def _equal_axes(x: torch.Tensor) -> torch.Tensor:
    """Which of the two whole slices an operand has is not known by its extent."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :, :] = x[i, :, :] * 2
    return out


@_kernel
def _in_order(x: torch.Tensor) -> torch.Tensor:
    """It has this form."""
    out = torch.empty_like(x)
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] * 2
    return out


@_kernel
def _a_store_of_rows_alone(x: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """Each block with a part of a row would store its element of ``first``."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * 2
        first[i] = x[i, 0]
    return out


@_kernel
def _shifted_rows(x: torch.Tensor) -> torch.Tensor:
    """A part of a row is no tile of it."""
    out = torch.empty_like(x)
    n = x.size(1)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, 0:n] * 2
    return out


@_kernel
def _positions(x: torch.Tensor) -> torch.Tensor:
    """An element is another one of its row."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = torch.flip(x[i, :], [1])
    return out


# Each of the nine has a reason of its own (in its docstring).
@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        (_softmax, ((256, 1000),)),
        (_in_place_first_row, ((512, 96),)),
        (_tile_sizes, ((512, 96),)),
        (_one_name_for_two_axes, ((512, 96), (3,))),
        (_equal_axes, ((16, 128, 128),)),
        (_in_order, ((256, 1000),)),
        (_a_store_of_rows_alone, ((256, 1000), (256,))),
        (_shifted_rows, ((256, 1000),)),
        (_positions, ((256, 1000),)),
    ],
    ids=lambda value: value.name if isinstance(value, helion.Kernel) else "",
)
def test_loops_that_launch_as_written(
    kernel: helion.Kernel[Any], shapes: tuple[tuple[int, ...], ...]
) -> None:
    bound = _bind(kernel, *shapes)
    assert loop_launches_of(bound.config_spec) is None


@_kernel
def _first_columns(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.tile(count):
        out[:, j] = x[:, j] * 2
    return out


def test_a_loop_whose_length_the_launch_alone_knows_keeps_its_form() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _first_columns._bind_isolated((torch.zeros(256, 1000), torch.tensor(9)))
    assert loop_launches_of(bound.config_spec) is None


def _relu_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) * y


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "shapes", "reference"),
    [
        (_columns, ((333, 130), (333, 130)), _relu_product),
        (_middle_axis, ((12, 300, 65),), lambda x: x * 2 + 1),
        (_last_axis_first, ((24, 100, 129), (24, 100, 129)), torch.add),
        (_scaled_rows, ((200, 1001), (200,)), lambda x, s: x * s[:, None]),
        (_transposed, ((97, 512), (512,)), lambda x, s: x.T + s[:, None]),
        (_two_outputs, ((512, 96), (512, 96)), lambda x, y: (x + 1) * 3),
    ],
    ids=["columns", "middle", "last_first", "implicit", "transposed", "two_outputs"],
)
def test_results(
    kernel: helion.Kernel[Any],
    shapes: tuple[tuple[int, ...], ...],
    reference: Callable[..., torch.Tensor],
) -> None:
    """Of matrices, and of the same ones one element further on in a wider buffer, where no
    row starts at a packet."""
    for first in (0, 1):
        args = [
            torch.randn(*shape[:-1], shape[-1] + 8, device=DEVICE)[
                ..., first : first + shape[-1]
            ]
            for shape in shapes
        ]
        want = reference(*args)
        bound = kernel.bind(tuple(args))
        config = separate_config(bound.config_spec)
        assert config is not None and len(config.config[CONFIGS_KEY]) == 1
        torch.testing.assert_close(bound.compile_config(config)(*args), want)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_loop_in_another_form_ahead_of_another_loop() -> None:
    x = torch.randn(1024, 300, device=DEVICE)
    bound = _columns_then_maxima.bind((x,))
    state = loop_launches_of(bound.config_spec)
    assert state is not None
    # (Another GPU keeps the loop as it is written.)
    assert ("whole_0" in inspect.getsource(state.loops[0].kernel.fn)) == (
        bound.config_spec.target_device_capability in POINTWISE_DEFAULT_CAPABILITIES
    )
    config = separate_config(bound.config_spec)
    assert config is not None and len(config.config[CONFIGS_KEY]) == 2
    torch.testing.assert_close(bound.compile_config(config)(x), (2 * x).amax(-1))
