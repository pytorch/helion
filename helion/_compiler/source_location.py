from __future__ import annotations

import contextlib
import re
import sys
import threading
import traceback
import typing
from typing import TYPE_CHECKING
from typing import Protocol
from typing import TypeVar

import torch.fx
from torch.fx.traceback import preserve_node_meta

from .symbolic_method_checks import replaced_in_this_thread
from .traceback_compat import format_frame_summary

if TYPE_CHECKING:
    import ast
    from collections.abc import Iterator
    import types
    from typing_extensions import Self

    from .ast_extension import ExtendedAST

    class _TLS(Protocol):
        locations: list[SourceLocation]

    _T = TypeVar("_T", ast.AST, ExtendedAST)


tls: _TLS = typing.cast("_TLS", threading.local())


class SourceLocation(traceback.FrameSummary):
    """Represents a location in the source code a node came from."""

    def __init__(
        self,
        lineno: int,
        colno: int,
        end_lineno: int,
        end_colno: int,
        name: str,
        filename: str,
    ) -> None:
        if sys.version_info >= (3, 11):
            super().__init__(
                lookup_line=False,
                lineno=lineno,
                end_lineno=end_lineno,
                colno=colno,
                end_colno=end_colno,
                name=name,
                filename=filename,
            )
        else:
            super().__init__(
                lookup_line=False,
                lineno=lineno,
                name=name,
                filename=filename,
            )
            self.end_lineno = end_lineno
            self.colno = colno
            self.end_colno = end_colno

    @staticmethod
    def from_ast(
        node: ast.AST, code: types.CodeType, column_offset: int
    ) -> SourceLocation:
        offset = code.co_firstlineno - 1
        return SourceLocation(
            # pyrefly: ignore [missing-attribute]
            node.lineno + offset,
            # pyrefly: ignore [missing-attribute]
            node.col_offset + column_offset,
            # pyrefly: ignore [missing-attribute]
            node.end_lineno + offset,
            # pyrefly: ignore [missing-attribute]
            node.end_col_offset + column_offset,
            filename=code.co_filename,
            name=code.co_name,
        )

    def to_ast(self, node: _T) -> _T:
        # pyrefly: ignore [missing-attribute]
        if "lineno" in node._attributes:
            # pyrefly: ignore [missing-attribute]
            node.lineno = self.lineno
            # pyrefly: ignore [missing-attribute]
            node.col_offset = self.colno
            # pyrefly: ignore [missing-attribute]
            node.end_lineno = self.end_lineno
            # pyrefly: ignore [missing-attribute]
            node.end_col_offset = self.end_colno
        return node

    def __str__(self) -> str:
        return f"{self.filename}:{self.lineno}"

    def __repr__(self) -> str:
        return f"<SourceLocation {re.sub(r'^.*/', '', self.filename)}:{self.lineno}>"

    def format(self) -> str:
        return format_frame_summary(self)

    def _key(self) -> tuple[str, int | None, int, int, int]:
        return (self.filename, self.lineno, self.colno, self.end_lineno, self.end_colno)

    def __hash__(self) -> int:
        return hash(self._key())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SourceLocation):
            return False
        return self._key() == other._key()

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __lt__(self, other: Self) -> bool:
        return self._key() < other._key()

    def __le__(self, other: Self) -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: Self) -> bool:
        return self._key() > other._key()

    def __ge__(self, other: Self) -> bool:
        return self._key() >= other._key()

    def __bool__(self) -> bool:
        return True

    def __enter__(self) -> None:
        try:
            tls.locations.append(self)
        except AttributeError:
            tls.locations = [self]

    def __exit__(self, *args: object) -> None:
        tls.locations.pop()


class UnknownLocation(SourceLocation):
    def __init__(self) -> None:
        super().__init__(0, 0, 0, 0, "<unknown>", "<unknown>")

    def __str__(self) -> str:
        return "unknown location"

    def __repr__(self) -> str:
        return "<unknown location>"

    def format(self) -> str:
        return "unknown location\n"

    def __bool__(self) -> bool:
        return False


class SyntheticLocation(SourceLocation):
    """Location for compiler-synthesized code that has no user source mapping.

    Unlike UnknownLocation which prints '# src[unknown]: [source unavailable]',
    SyntheticLocation suppresses location comments entirely.
    """

    def __init__(self) -> None:
        super().__init__(0, 0, 0, 0, "", "<synthetic>")

    def __str__(self) -> str:
        return "synthetic location"

    def __repr__(self) -> str:
        return "<synthetic location>"

    def format(self) -> str:
        return "synthetic location\n"

    def __bool__(self) -> bool:
        return False


def current_location() -> SourceLocation:
    try:
        return tls.locations[-1]
    except (AttributeError, IndexError):
        return UnknownLocation()


@contextlib.contextmanager
def nodes_have_locations() -> Iterator[None]:
    """A node that this thread traces in the block gets ``meta["location"]``, where the
    thread is in the kernel, and that line as its ``stack_trace``.

    FX can copy both from its ``current_meta``, but the process has that once.  A thread
    that generates the code of another kernel enters and leaves locations meanwhile, so a
    node would get the line of the other kernel, or none::

        with node.meta["location"]:  # KeyError: 'location'
    """
    traced = torch.fx.proxy.TracerBase.create_node

    def create_node(
        tracer: torch.fx.proxy.TracerBase, *args: object, **kwargs: object
    ) -> torch.fx.Node:
        node = traced(tracer, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        if location := current_location():
            node.meta["location"] = location
            node.stack_trace = "".join(location.format().splitlines(True)[:2])
        else:
            # (FX gives it that of the node which an outer trace is at.)
            node.meta.pop("stack_trace", None)
        return node

    with (
        # (First, for its lock: FX preserves the metadata in the whole process.)
        replaced_in_this_thread(torch.fx.proxy.TracerBase, "create_node", create_node),
        # (For ``meta["original_aten"]``.)
        preserve_node_meta(),
    ):
        yield
