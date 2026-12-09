"""A store of an ``hl.split`` view through a ``:``, under CuTe, without a
GPU: the kernels render on the CPU and the ones that compile run thread by
thread against eager PyTorch.

The view's dim has no block of its own: every thread holds the element at a
sub-coordinate of its lane, and a store addresses a ``:`` there by that
coordinate.  A dim that a broadcast widens is no dim of the view and keeps
no coordinate.  The re-addressing exists only for a subscript without a
tensor index, so beside one the store is refused.
``test_cute_split_view_consumers.py`` runs the same kernels on the GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import split_view_store_kernels as kernels
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders generated code"),
]

_N = 32


def _inputs(d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x`` of ``_N`` x ``d``, a permutation of its rows and an index
    tensor whose first element is 3."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(_N, d, generator=generator)
    return x, torch.randperm(_N, generator=generator), torch.tensor([3, 0])


def _rendered(
    kernel: Kernel[object],
    args: tuple[torch.Tensor, ...],
    threads: int | None = None,
    layout: dict[str, list[int]] | None = None,
) -> str:
    """The kernel's code with one tile of ``_N`` rows, at the default thread
    layout, with ``threads`` threads for every block (vector width 1), or
    at ``layout``."""
    kernel.reset()
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        layout = dict(layout or {})
        if threads is not None:
            entries = len(bound.config_spec.num_threads)
            layout = {
                "num_threads": [threads] * entries,
                "cute_vector_widths": [1] * entries,
            }
        return bound.to_code(helion.Config(block_sizes=[_N], **layout))


@pytest.mark.parametrize(
    "name",
    [
        "through_tile_index",
        "pairs_through_tile_index",
        "behind_int_through_tile_index",
        "through_two_columns",
        "behind_zero_dim_index",
    ],
)
def test_a_view_dim_on_a_slice_beside_a_tensor_index_is_refused(name: str) -> None:
    """The store's re-addressing maps the value's dims to the subscript's
    entries with a walk that has no mapping for a tensor index, one of no
    dims included, and then left the ``:`` at each thread's own lane: 224
    of the 256 stored elements were wrong, where ``out[tile, :] = b`` and
    ``out[3, tile, :] = b`` are right."""
    x, cols, idx = _inputs(16)
    index = idx if name == "behind_zero_dim_index" else cols
    with pytest.raises(
        exc.BackendUnsupported, match="through ':' beside a tensor index"
    ):
        _rendered(getattr(kernels, name), (x, index))


def test_a_store_beside_a_tensor_index_is_refused_at_the_layout_it_was_right_at() -> (
    None
):
    """With eight threads for the view's source block and for the ``:``'s
    block, as many as the view's coordinate has values, each thread holds
    one column of the ``:`` and the view's elements of that column: the
    store was right there without the re-addressing, and wrong at the
    default layout and at every other thread count (224 of 256 elements).
    It is refused there like everywhere else.  A store that is right by
    one layout only is no program that works, and keeping that layout
    would take a proof that exists for nothing else; do not exempt it."""
    x, cols, _ = _inputs(16)
    with pytest.raises(
        exc.BackendUnsupported, match="through ':' beside a tensor index"
    ):
        _rendered(kernels.through_tile_index, (x, cols), threads=8)


def test_a_view_dim_of_one_element_broadcasts_without_its_coordinate() -> None:
    """A view dim of one element (the pairs of a row of two) has a
    coordinate, always 0.  ``expand``, an element-wise op and ``torch.where``
    carried it to the dim they widened, and the store addressed the ``:`` by
    it: every column of the result was written at column 0 (224 of 256
    elements wrong, or all of them), and under a mask of the wide operand
    the store was refused for meeting another coordinate.  A store that
    broadcasts the dim itself was refused."""
    generator = torch.Generator().manual_seed(0)
    args = (
        torch.randn(_N, 2, generator=generator),
        torch.randn(_N, 8, generator=generator),
        torch.randn(8, generator=generator),
    )
    code = _rendered(kernels.pair_column_widened, args)
    actual = execute_thread_program(code, args).result
    expected = kernels.pair_column_widened_reference(*args)
    assert len(actual) == len(expected)
    for position, (got, want) in enumerate(zip(actual, expected, strict=True)):
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=f"output {position}")


def test_a_view_of_fewer_dims_than_its_subscript_is_stored() -> None:
    """``hl.store`` broadcasts a value of fewer dims than its subscript over
    the leading dims, so the value's dims are the access's trailing ones.
    The re-addressing paired them only at equal counts and otherwise left
    the ``:`` at each thread's own lane: 896 of 1024 elements were wrong
    behind a leading ``:``, 224 of 256 behind a new axis."""
    x = _inputs(16)[0]
    code = _rendered(kernels.over_leading_dims, (x,))
    planes, plain = execute_thread_program(code, (x,)).result
    torch.testing.assert_close(planes, x[:, 8:].expand(4, _N, 8), rtol=0, atol=0)
    torch.testing.assert_close(plain, x[:, 8:], rtol=0, atol=0)


def test_a_view_of_fewer_dims_under_explicit_thread_counts() -> None:
    """The planes' ``:`` is a dim of the access that the value lacks, and
    keeps the lane of its own block.  With eight threads for every block,
    more than the four planes, it has a thread axis of its own and the
    store is right.  With two, it indexes the thread axis of the view's
    source block, whose lane the store reads for the column: that layout is
    refused, as it is for a value of the access's dims."""
    x = _inputs(16)[0]
    code = _rendered(kernels.over_leading_dims, (x,), threads=8)
    planes, plain = execute_thread_program(code, (x,)).result
    torch.testing.assert_close(planes, x[:, 8:].expand(4, _N, 8), rtol=0, atol=0)
    torch.testing.assert_close(plain, x[:, 8:], rtol=0, atol=0)
    with pytest.raises(exc.BackendUnsupported, match="meets the lane of block"):
        _rendered(kernels.over_leading_dims, (x,), threads=2)


def test_a_view_dim_of_one_element_beside_a_tensor_index_is_stored() -> None:
    """A view dim of one element has a coordinate that does not vary: every
    thread holds that element, whatever its lane of the ``:``, so the store
    stays without the re-addressing (the pairs of a row of two).  Two more
    stores are not judged at all, their values having no view dim: the
    pairs broadcast by ``expand``, and the halves of a row of two, whose dim
    of one element has no coordinate.  The store through tiles, ints and
    ``:`` that the refusal points to stays too."""
    narrow, cols, idx = _inputs(2)
    wide = _inputs(16)[0]
    by_cols = torch.zeros(_N, 1)
    by_cols[cols] = narrow[:, 1:]
    expanded_by_cols = torch.zeros(_N, 8)
    expanded_by_cols[cols] = narrow[:, 1:].expand(_N, 8)
    at_three = torch.zeros(4, _N, 1)
    at_three[3] = narrow[:, 1:]
    at_three_by_cols = torch.zeros(4, _N, 1)
    at_three_by_cols[3, cols] = narrow[:, 1:]
    diagonal = torch.zeros(_N, _N, 1)
    diagonal[cols, cols] = narrow[:, 1:]
    wide_at_three = torch.zeros(4, _N, 8)
    wide_at_three[3] = wide[:, 8:]
    for kernel, args, expected in (
        (kernels.pairs_through_tile_index, (narrow, cols), by_cols),
        (
            kernels.pairs_expanded_through_tile_index,
            (narrow, cols),
            expanded_by_cols,
        ),
        (kernels.through_tile_index, (narrow, cols), by_cols),
        (kernels.behind_int_through_tile_index, (narrow, cols), at_three_by_cols),
        (kernels.through_two_columns, (narrow, cols), diagonal),
        (kernels.behind_zero_dim_index, (narrow, idx), at_three),
        (kernels.behind_int, (wide,), wide_at_three),
    ):
        run = execute_thread_program(_rendered(kernel, args), args)
        torch.testing.assert_close(
            run.result, expected, rtol=0, atol=0, msg=kernel.fn.__name__
        )


def test_a_view_dim_on_a_slice_into_a_stack_tensor_is_refused() -> None:
    """A store into a stack tensor takes its address from the pointer and
    the subscript and is not re-addressed.  ``hl.split`` refuses most thread
    layouts of this kernel itself: its exchange would read an element that
    another iteration of a lane loop staged.  With every source column in
    a vector lane (here eight threads of vector width 2 for sixteen
    columns) there is no such loop, and the store rendered with each
    thread's element at its own lane of the ``:``: 224 of 256 elements
    wrong at each of the 60 layouts of that kind run on a B200.  The store
    of a plain value renders there."""
    x = _inputs(16)[0]
    out = torch.zeros(_N, 8)
    pointers = torch.tensor([out.data_ptr()], dtype=torch.uint64)
    args = (x, pointers, out)
    with pytest.raises(exc.BackendUnsupported, match="through ':' into a stack tensor"):
        _rendered(
            kernels.into_stack_tensor,
            args,
            layout={"num_threads": [1, 8, 8], "cute_vector_widths": [2, 2, 2]},
        )
    plain = _rendered(
        kernels.plain_into_stack_tensor,
        args,
        layout={"num_threads": [1, 8], "cute_vector_widths": [2, 2]},
    )
    assert ".store(" in plain


@pytest.mark.parametrize("name", ["filled_under_view_mask", "pair_under_view_mask"])
def test_a_view_mask_over_a_slice_the_value_does_not_address_is_refused(
    name: str,
) -> None:
    """A store's mask is read at its own coordinate.  Where the stored value
    broadcasts over the ``:`` (one column of ones, or a view dim of one
    element, which fills the slice without re-addressing it), the ``:``
    keeps each thread's own lane, and a mask that is a split view was read
    at another column than the one stored: half of the elements were wrong
    for columns of alternating sign."""
    x = _inputs(16)[0]
    args = (x,) if name == "filled_under_view_mask" else (x, _inputs(2)[0])
    with pytest.raises(
        exc.BackendUnsupported,
        match="the mask .* over ':' that the store addresses by another coordinate",
    ):
        _rendered(getattr(kernels, name), args)


def test_a_view_mask_is_refused_at_the_layout_the_store_was_right_at() -> None:
    """With the same thread count above one for the view's source block
    and for the ``:``'s block (vector width 1), a thread's lane of the
    ``:`` is the mask's column: the masked store of ones was right there,
    and wrong at the default layout and with one thread (half of the
    elements for columns of alternating sign).  It is refused there like
    everywhere else: a store that is right by one family of layouts is no
    program that works, and exempting it would take a proof that exists
    for nothing else; do not exempt it."""
    x = _inputs(16)[0]
    with pytest.raises(
        exc.BackendUnsupported,
        match="the mask .* over ':' that the store addresses by another coordinate",
    ):
        _rendered(kernels.filled_under_view_mask, (x,), threads=4)


def test_a_view_mask_at_the_coordinate_the_store_addresses_is_stored() -> None:
    """Where the stored value is the view the mask is taken of, the ``:`` is
    re-addressed by the coordinate the mask is read at; and a mask whose
    view dim has one element is the same for every thread."""
    x = _inputs(16)[0]
    narrow = _inputs(2)[0]
    half = x[:, 8:]
    zeros = torch.zeros_like(half)
    for kernel, args, expected in (
        (kernels.view_under_its_mask, (x,), torch.where(half > 0, half, zeros)),
        (
            kernels.view_under_pair_mask,
            (x, narrow),
            torch.where(narrow[:, 1:] > 0, half, zeros),
        ),
    ):
        run = execute_thread_program(_rendered(kernel, args), args)
        torch.testing.assert_close(
            run.result, expected, rtol=0, atol=0, msg=kernel.fn.__name__
        )
