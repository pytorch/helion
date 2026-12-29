from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ParamSpec
from typing import TypeVar
from typing import cast
from typing_extensions import Self

import torch

from .. import exc
from .tile_interface import TileInterface

if TYPE_CHECKING:
    from collections.abc import Callable

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _width_arithmetic(op: Callable[_P, _T]) -> Callable[_P, _T]:
    def apply(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        if op in (int.__add__, int.__sub__) and isinstance(args[1], RefTile):
            # Let the tile handle the offset, as for a plain integer.
            return cast("_T", NotImplemented)
        result = op(*args, **kwargs)
        if type(result) is int:
            size = _BlockSize(result)
            # Preserve a shifted range end (begin + block_size) and
            # exact rescalings. Two widths can cancel to a literal, and
            # (block_size // 2) * 2 need not be the original width.
            width = cast("_BlockSize", args[0])
            scale = width._scale
            if op not in (int.__pos__, int.__abs__):
                if len(args) != 2 or type(args[1]) is not int:
                    return cast("_T", size)
                factor = args[1]
                if op in (int.__mul__, int.__rmul__):
                    scale *= factor
                elif op is int.__floordiv__ and scale % factor == 0:
                    scale //= factor
                elif op not in (int.__add__, int.__radd__, int.__sub__):
                    return cast("_T", size)
            size._scale = scale
            size._source = width._source if width._source is not None else width
            return cast("_T", size)
        if isinstance(result, tuple):  # divmod
            return cast("_T", tuple(_BlockSize(v) for v in result))
        # Preserve non-integer powers and NotImplemented for reflected ops.
        return result

    return apply


_width_floordiv = _width_arithmetic(int.__floordiv__)


class _BlockSize(int):
    """A reference width, including integer shape arithmetic on it.

    A range identifies a tile by the original width's identity. A reshape
    also distinguishes widths derived from it from equal integer literals.
    Explicit conversions like int(width) always give a plain int.
    """

    _source: _BlockSize | None = None
    _scale: int = 1

    __pos__ = _width_arithmetic(int.__pos__)
    __neg__ = _width_arithmetic(int.__neg__)
    __abs__ = _width_arithmetic(int.__abs__)
    __invert__ = _width_arithmetic(int.__invert__)
    __mul__ = _width_arithmetic(int.__mul__)
    __rmul__ = _width_arithmetic(int.__rmul__)
    __rfloordiv__ = _width_arithmetic(int.__rfloordiv__)
    __mod__ = _width_arithmetic(int.__mod__)
    __rmod__ = _width_arithmetic(int.__rmod__)
    __divmod__ = _width_arithmetic(int.__divmod__)
    __rdivmod__ = _width_arithmetic(int.__rdivmod__)
    __pow__ = _width_arithmetic(int.__pow__)
    __rpow__ = _width_arithmetic(int.__rpow__)
    __add__ = _width_arithmetic(int.__add__)
    __radd__ = _width_arithmetic(int.__radd__)
    __sub__ = _width_arithmetic(int.__sub__)
    __rsub__ = _width_arithmetic(int.__rsub__)
    __lshift__ = _width_arithmetic(int.__lshift__)
    __rlshift__ = _width_arithmetic(int.__rlshift__)
    __rshift__ = _width_arithmetic(int.__rshift__)
    __rrshift__ = _width_arithmetic(int.__rrshift__)
    __and__ = _width_arithmetic(int.__and__)
    __rand__ = _width_arithmetic(int.__rand__)
    __or__ = _width_arithmetic(int.__or__)
    __ror__ = _width_arithmetic(int.__ror__)
    __xor__ = _width_arithmetic(int.__xor__)
    __rxor__ = _width_arithmetic(int.__rxor__)
    __round__ = _width_arithmetic(int.__round__)
    __ceil__ = _width_arithmetic(int.__ceil__)
    __floor__ = _width_arithmetic(int.__floor__)
    __trunc__ = _width_arithmetic(int.__trunc__)
    bit_length = _width_arithmetic(int.bit_length)
    bit_count = _width_arithmetic(int.bit_count)

    def __floordiv__(self, other: int) -> int:
        from ..runtime.ref_mode import _factory_size

        return _width_floordiv(self, cast("int", _factory_size(other)))


class RefTile(TileInterface, int):
    """A tile is its live length in a shape and its slice in an index.

    torch.Size keeps int subclasses intact, but coerces other objects
    through __index__ to plain ints. Keep the tile itself so two tiles
    and a literal of the same length remain distinguishable by identity.
    Dispatch through RefModeTorchFunctionMode: defining __torch_function__
    here prevents PyTorch from parsing variadic sizes like expand(t, 2).
    """

    _slice: slice
    _block_size: int
    _extent_begin: int
    _extent_end: int

    def __new__(
        cls,
        begin: int,
        end: int,
        block_size: int,
        extent_begin: int,
        extent_end: int,
    ) -> Self:
        from ..runtime.ref_mode import is_in_ref_mode_context

        assert is_in_ref_mode_context()
        self = int.__new__(cls, end - begin)
        self._slice = slice(begin, end, None)
        self._block_size = (
            _BlockSize(block_size) if end - begin < block_size else block_size
        )
        self._extent_begin = extent_begin
        self._extent_end = extent_end
        return self

    # Python integer offsets use indices. Let tensor operands dispatch
    # through RefModeTorchFunctionMode in either order.
    def __add__(self, other: object) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        return self._offset(other, torch.add)

    def __radd__(self, other: object) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        return self._offset(other, torch.add, reverse=True)

    def __sub__(self, other: object) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        return self._offset(other, torch.sub)

    def __rsub__(self, other: object) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        return self._offset(other, torch.sub, reverse=True)

    def _offset(
        self, other: object, func: Callable[..., torch.Tensor], *, reverse: bool = False
    ) -> torch.Tensor:
        from ..runtime.ref_mode import _factory_size

        if isinstance(other, torch.Tensor):
            return NotImplemented
        if not isinstance(other, int) or isinstance(other, RefTile):
            raise exc.IncorrectTileUsage(func)
        offset = _factory_size(other)
        return func(offset, self.index) if reverse else func(self.index, offset)

    # Floor division in the compiled kernel acts on the whole block,
    # even if torch.Size exposes only its live prefix.
    def __floordiv__(self, other: int) -> int:
        from ..runtime.ref_mode import _factory_size

        return self._block_size // cast("int", _factory_size(other))

    def __rfloordiv__(self, other: int) -> int:
        return other // self._block_size

    def __repr__(self) -> str:
        return f"RefTile({self._slice!r})"

    @property
    def _live_size(self) -> int:
        return int(self)

    def _owns_width(self, value: object) -> bool:
        return value is self._block_size or (
            isinstance(value, _BlockSize)
            and value._source is self._block_size
            and value._scale == 1
        )

    @property
    def index(self) -> torch.Tensor:
        """Return tensor of indices for .index attribute access in ref mode:
        Int32, or Int64 where a coordinate does not fit Int32 (a tile shifted
        past 2**31), as compiled code widens such a grid's coordinates, and
        where the kernel's index dtype is Int64."""
        from .._compiler.compile_environment import CompileEnvironment
        from ..runtime.ref_mode import record_tile_load

        env = CompileEnvironment.current()
        start, stop = self._slice.start, self._slice.stop
        int32 = torch.iinfo(torch.int32)
        if stop <= start or (int32.min <= start and stop - 1 <= int32.max):
            # The kernel's index dtype, as in compiled code, when it is int64.
            # Keep narrower coordinates in int32 for arithmetic with a
            # loaded tile (reference-mode-tile-index-narrow-index-dtype).
            dtype = torch.int64 if env.index_dtype == torch.int64 else torch.int32
            result = torch.arange(start, stop, dtype=dtype, device=env.device)
        else:
            # The stop itself may not fit Int64 (2**63).
            result = start + torch.arange(
                stop - start, dtype=torch.int64, device=env.device
            )
        return record_tile_load(result, [self])
