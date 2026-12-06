"""Triton-backend codegen for the Philox words of ``helion.language.random_ops``.

``hl.rand``, ``hl.randint``, ``hl.rand4x`` and the implicit ``torch.rand``
family draw their words through ``random_ops._philox_word`` on this backend
(``TritonBackend.lowers_philox_words``), which prints Triton's own Philox4x32-10:
``tl.randint4x`` computes ``random_ops._philox_uint32x4``'s words, so the shared
offset, conversion and Box-Muller arithmetic around it gives the same bits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...language import _decorators
from ...language.random_ops import _philox_word
from ..ast_extension import expr_from_string

if TYPE_CHECKING:
    import ast

    from ..inductor_lowering import CodegenState


@_decorators.codegen(_philox_word, "triton")
def _(state: CodegenState) -> ast.AST:
    # Both operands are int64: ``randint4x`` splits the seed into the key
    # (low word, high word) and the offset into the counter (low word, high
    # word, 0, 0), as ``_philox_uint32x4`` does. Its uint32 words zero-extend.
    # Triton's CSE merges the calls that draw several words of one offset.
    word = state.proxy_arg(2)
    assert isinstance(word, int) and 0 <= word < 4
    return expr_from_string(
        f"tl.randint4x({{seed}}, {{offset}})[{word}].to(tl.int64)",
        seed=state.ast_arg(0),
        offset=state.ast_arg(1),
    )
