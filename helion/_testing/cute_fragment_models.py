"""CPU models of generated CuTe fragment code that several test modules share.

The network top-k helper at the end executes the source text of the warp
model above it, with some lines replaced, in a namespace of its own.  A
module-level name that the helper does not pass in does not exist there,
which is why the model imports ``operator`` and ``numpy`` in its body.  The
names in the model's annotations need not exist there: ``compile`` inherits
this module's ``from __future__ import annotations``, so the annotations of
the executed text are not evaluated.

The model of independent fragment phases is ``simulate_independent_fragment``
of ``helion._testing.cute_fragment_simulator``.
"""

from __future__ import annotations

import ast
from collections import Counter
import inspect
import itertools
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import numpy as np
import torch

from helion._testing.cute_register_model import execute_register_plan_events
from helion._testing.cute_register_model import gather_registers

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterable
    from typing import Any
    from typing import SupportsInt


def _simulate_fragment_warp_reduction(
    source: str,
    inputs: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
    blocks: int,
    threads: int = 128,
    *,
    allow_lane_stores: bool = False,
) -> SimpleNamespace:
    """Execute emitted scalar programs with real 32-lane shuffle exchanges.

    Ordinary fragment element loops run each element once per phase. Cooperative
    element loops run 32 Python generators in lockstep; a yielded shuffle reads
    the peer's value from the same instruction before any lane advances. This
    checks generated addressing, identities and full participation, not CUDA's
    implementation of shuffle/barrier intrinsics.
    """
    import operator

    import numpy as np

    state = SimpleNamespace(lane=None, exchanges=0, leader_stores=0)

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor, self.offset = tensor, offset

        def __add__(self, offset: SupportsInt) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset))

        def load(self) -> float:
            assert 0 <= self.offset < self.tensor.numel()
            return self.tensor.reshape(-1)[self.offset].item()

        def store(self, value: np.generic | float) -> None:
            assert 0 <= self.offset < self.tensor.numel()
            # Preserve Int64 low bits rather than converting through float.
            self.tensor.reshape(-1)[self.offset] = (
                value.item() if isinstance(value, np.generic) else value
            )

    class Shared:
        def __init__(self, dtype: Callable[[Any], Any], layout: Iterable[int]) -> None:
            self.values: list[Any] = [None] * math.prod(layout)
            self.dtype = dtype

        def __getitem__(self, index: SupportsInt) -> object:
            assert 0 <= int(index) < len(self.values)
            assert self.values[int(index)] is not None, f"read before write: {index}"
            return self.values[int(index)]

        def __setitem__(self, index: SupportsInt, value: object) -> None:
            assert 0 <= int(index) < len(self.values)
            if state.lane is not None:
                assert allow_lane_stores or state.lane == 0, (
                    "a nonleader wrote a cooperative result"
                )
                state.leader_stores += 1
            self.values[int(index)] = self.dtype(value)

    class Allocator:
        def allocate_tensor(
            self,
            dtype: Callable[[Any], Any],
            layout: Iterable[int],
            byte_alignment: int,
        ) -> Shared:
            return Shared(dtype, layout)

    def run_warp(function: Callable[[int], Generator[Any, Any, None]]) -> None:
        lanes = [function(lane) for lane in range(32)]

        def advance(values: list[Any] | None = None) -> list[Any]:
            events = []
            for lane, program in enumerate(lanes):
                state.lane = lane
                try:
                    events.append(
                        next(program) if values is None else program.send(values[lane])
                    )
                except StopIteration:
                    events.append(None)
            state.lane = None
            assert all(event is None for event in events) or all(
                event is not None for event in events
            ), "partial-warp collective participation"
            return events

        events = advance()
        while events[0] is not None:
            offset, kind = events[0][1:]
            assert all(event[1:] == (offset, kind) for event in events)
            if kind == "index":
                assert 0 <= offset < 32
                peers = [events[offset][0] for lane in range(32)]
            else:
                assert offset in (16, 8, 4, 2, 1)
                peers = [
                    events[
                        lane ^ offset
                        if kind == "bfly"
                        else max(lane - offset, lane if lane < offset else 0)
                    ][0]
                    for lane in range(32)
                ]
            state.exchanges += 1
            events = advance(peers)

    class Shuffle(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            kind = {
                "cute.arch.shuffle_sync_bfly": "bfly",
                "cute.arch.shuffle_sync_up": "up",
                "cute.arch.shuffle_sync": "index",
            }.get(ast.unparse(node.func))
            if kind is None:
                return self.generic_visit(node)
            kwargs = {keyword.arg: keyword.value for keyword in node.keywords}
            assert ast.literal_eval(kwargs["mask"]) == 0xFFFFFFFF
            assert ast.literal_eval(kwargs["mask_and_clamp"]) == (
                0 if kind == "up" else 31
            )
            assert len(node.args) == (2 if kind == "index" else 1)
            offset = node.args[1] if kind == "index" else kwargs["offset"]
            return ast.Yield(
                ast.Tuple([node.args[0], offset, ast.Constant(kind)], ast.Load())
            )

    class SerialPhases(ast.NodeTransformer):
        def visit_For(self, node: ast.For) -> ast.AST:
            if not isinstance(node.target, ast.Name) or not node.target.id.startswith(
                "fragment_index"
            ):
                return self.generic_visit(node)
            assert isinstance(node.iter, ast.Call) and len(node.iter.args) == 3
            cooperative = isinstance(node.iter.args[0], ast.BinOp) and isinstance(
                node.iter.args[0].op, ast.FloorDiv
            )
            if cooperative:
                start = node.iter.args[0]
                assert isinstance(start, ast.BinOp)
                assert isinstance(start.left, ast.Name)
                assert ast.literal_eval(start.right) == 32
                assert ast.literal_eval(node.iter.args[2]) == threads // 32
                count = ast.literal_eval(node.iter.args[1])
                ownership = [
                    list(range(thread // 32, count, threads // 32))
                    for thread in range(threads)
                ]
                for warp in range(threads // 32):
                    assert all(
                        indices == ownership[warp * 32]
                        for indices in ownership[warp * 32 : (warp + 1) * 32]
                    )
                assert Counter(
                    index
                    for thread in range(0, threads, 32)
                    for index in ownership[thread]
                ) == Counter(range(count))
                function = ast.parse("def _warp_element(_lane):\n    pass").body[0]
                assert isinstance(function, ast.FunctionDef)
                function.body = [
                    ast.Assign(
                        [ast.Name(start.left.id, ast.Store())],
                        ast.Name("_lane", ast.Load()),
                    ),
                    *[Shuffle().visit(statement) for statement in node.body],
                ]
                assert any(isinstance(item, ast.Yield) for item in ast.walk(function))
                node.body = [
                    function,
                    ast.Expr(
                        ast.Call(
                            ast.Name("_run_warp", ast.Load()),
                            [ast.Name("_warp_element", ast.Load())],
                            [],
                        )
                    ),
                ]
            node.iter.args[0] = ast.Constant(0)
            node.iter.args[2] = ast.Constant(1)
            return node

    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    function.decorator_list = []
    for parent in ast.walk(function):
        for _, body in ast.iter_fields(parent):
            if not isinstance(body, list):
                continue
            phases = [
                index
                for index, statement in enumerate(body)
                if (
                    isinstance(statement, ast.For)
                    and isinstance(statement.target, ast.Name)
                    and statement.target.id.startswith("fragment_index")
                )
            ]
            # Code cleanup removes the redundant first/last barrier and merges
            # adjacent barriers. Every dependent fragment phase still needs a
            # CTA barrier before the following phase can read/reuse its storage.
            for before, after in itertools.pairwise(phases):
                assert any(
                    ast.unparse(statement) == "cute.arch.sync_threads()"
                    for statement in body[before + 1 : after]
                )
    function = SerialPhases().visit(function)
    constants = [node for node in tree.body if isinstance(node, ast.Assign)]
    for block in range(blocks):
        environment: dict[str, Any] = {
            "operator": operator,
            "_cute_python_mod": operator.mod,
            "_run_warp": run_warp,
            "cutlass": SimpleNamespace(
                Float16=np.float16,
                BFloat16=lambda value: torch.tensor(float(value)).bfloat16().item(),
                Float32=np.float32,
                Float64=np.float64,
                Int32=np.int32,
                Int64=np.int64,
                Uint32=np.uint32,
                Uint64=np.uint64,
                Boolean=bool,
                utils=SimpleNamespace(SmemAllocator=Allocator),
            ),
            "cute": SimpleNamespace(
                math=SimpleNamespace(
                    min=lambda a, b, propagate_nan=False: (
                        np.minimum(a, b) if propagate_nan else np.fmin(a, b)
                    ),
                    max=lambda a, b, propagate_nan=False: (
                        np.maximum(a, b) if propagate_nan else np.fmax(a, b)
                    ),
                ),
                make_layout=lambda shape: shape,
                arch=SimpleNamespace(
                    thread_idx=lambda: (0, 0, 0),
                    block_idx=lambda block=block: (block, 0, 0),
                    sync_threads=lambda: None,
                    fmax=lambda a, b, nan=False: (
                        np.maximum(a, b) if nan else np.fmax(a, b)
                    ),
                    fmin=lambda a, b, nan=False: (
                        np.minimum(a, b) if nan else np.fmin(a, b)
                    ),
                ),
            ),
        }
        for name, tensor in (inputs | outputs).items():
            environment[name] = SimpleNamespace(
                iterator=Pointer(tensor), layout=SimpleNamespace(stride=tensor.stride())
            )
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[*constants, function], type_ignores=[])
                ),
                "<generated-fragment-warp-cpu>",
                "exec",
            ),
            environment,
        )
        environment[function.name](
            *(environment[arg.arg] for arg in function.args.args)
        )
    return state


def _patch_model(text: str, old: str, new: str) -> str:
    """``text``, the source of the model above, with ``old`` replaced by ``new``.

    The network top-k model below is that model with some of its lines
    replaced.  A replacement that matches nothing would leave the model as
    it was, and one that matches twice would change a line it was not
    written for; the tests that use the model would fail far from the cause
    or not at all.  So ``old`` has to be in ``text`` exactly once.
    """
    count = text.count(old)
    assert count == 1, (
        f"the fragment model has the text {old!r} {count} times, not once"
    )
    return text.replace(old, new)


def _simulate_network_topk_fragment(
    source: str,
    inputs: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
    blocks: int,
    threads: int = 128,
) -> SimpleNamespace:
    """Execute scalar instructions or ordinary compact-plan tensor operations.

    Encoding, masks, physical row ownership, cyclic slots, payload gathers and
    shared lifetime also execute the emitted AST. Every compare-exchange and
    shuffle participates in the model, with no replacement selection oracle.
    SDK and native tests separately verify compact-plan TensorSSA lowering.
    """
    text = inspect.getsource(_simulate_fragment_warp_reduction)
    text = _patch_model(
        text,
        "        def visit_Call(self, node: ast.Call) -> ast.AST:\n",
        "        def visit_Call(self, node: ast.Call) -> ast.AST:\n"
        "            if ast.unparse(node.func) == '_cute_execute_register_plan':\n"
        "                return ast.Yield(ast.Tuple([ast.Tuple(node.args, ast.Load()), ast.Constant(0), ast.Constant('register_plan')], ast.Load()))\n",
    )
    text = _patch_model(
        text,
        '            if kind == "index":\n',
        '            if kind == "register_plan":\n'
        "                peers, count = _execute_register_plan_events(events)\n"
        "                state.exchanges += count\n"
        "                events = advance(peers)\n"
        "                continue\n"
        '            if kind == "index":\n',
    )
    text = _patch_model(
        text,
        '"operator": operator,',
        '"operator": operator, "_bitcast": _bitcast, '
        '"_cute_gather_registers": _gather_registers,',
    )
    text = _patch_model(
        text,
        "Float16=np.float16,",
        "Float16=np.float16, Int16=np.int16, range_constexpr=range,",
    )
    text = _patch_model(
        text,
        "BFloat16=lambda value: torch.tensor(float(value)).bfloat16().item(),",
        "BFloat16=_bfloat16,",
    )
    text = _patch_model(
        text,
        "make_layout=lambda shape: shape,",
        "make_layout=lambda shape: shape, make_rmem_tensor=lambda shape, dtype: np.empty(shape, dtype=dtype),",
    )
    text = _patch_model(
        text,
        "assert all(event[1:] == (offset, kind) for event in events)",
        "assert all(event[2] == kind for event in events)",
    )
    text = _patch_model(
        text,
        """                assert 0 <= offset < 32
                peers = [events[offset][0] for lane in range(32)]""",
        """                assert all(0 <= event[1] < 32 for event in events)
                peers = [events[event[1]][0] for event in events]""",
    )
    text = _patch_model(
        text,
        "assert offset in (16, 8, 4, 2, 1)",
        "assert 0 <= offset < 32 and all(event[1] == offset for event in events)",
    )
    text = _patch_model(
        text,
        'ast.literal_eval(kwargs["mask"])',
        'ast.literal_eval(kwargs.get("mask", ast.Constant(0xFFFFFFFF)))',
    )
    text = _patch_model(
        text,
        'ast.literal_eval(kwargs["mask_and_clamp"])',
        'ast.literal_eval(kwargs.get("mask_and_clamp", ast.Constant(0 if kind == "up" else 31)))',
    )
    text = _patch_model(
        text,
        'assert len(node.args) == (2 if kind == "index" else 1)',
        "assert 1 <= len(node.args) <= 2",
    )
    text = _patch_model(
        text,
        'offset = node.args[1] if kind == "index" else kwargs["offset"]',
        'offset = kwargs.get("offset", node.args[1] if len(node.args) == 2 else None)\n            assert offset is not None',
    )
    # The scalar model's Pointer is contiguous-only. Keep actual storage strides
    # and offsets here, exactly as the independent fragment pointer model does.
    text = _patch_model(
        text,
        """            assert 0 <= self.offset < self.tensor.numel()
            return self.tensor.reshape(-1)[self.offset].item()""",
        """            storage = self.tensor.as_strided((self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),), (1,), storage_offset=0)
            offset = self.tensor.storage_offset() + int(self.offset)
            assert 0 <= offset < storage.numel()
            value = storage[offset]
            return value.clone() if value.dtype == torch.bfloat16 else value.item()""",
    )

    def bfloat16(value: torch.Tensor | np.generic | float) -> torch.Tensor:
        # Tensor casts retain a loaded BF16 NaN's payload and sign.
        if isinstance(value, torch.Tensor):
            return value.to(torch.bfloat16)
        return torch.tensor(float(value), dtype=torch.bfloat16)

    namespace: dict[str, Any] = {
        "ast": ast,
        "_bfloat16": bfloat16,
        "_execute_register_plan_events": execute_register_plan_events,
        "_gather_registers": gather_registers,
        "math": math,
        "torch": torch,
        "SimpleNamespace": SimpleNamespace,
        "Counter": Counter,
        "itertools": itertools,
    }

    def bitcast(
        value: torch.Tensor | np.generic | float, dtype: type[np.generic]
    ) -> np.generic:
        if isinstance(value, torch.Tensor):
            assert value.dtype == torch.bfloat16 and dtype == np.int16
            return np.int16(value.view(torch.int16).item())
        return cast("np.generic", np.asarray(value).view(dtype)[()])

    class Bitcasts(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.Call:
            node = cast("ast.Call", self.generic_visit(node))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "bitcast":
                return ast.copy_location(
                    ast.Call(
                        ast.Name("_bitcast", ast.Load()),
                        [node.func.value, *node.args],
                        [],
                    ),
                    node,
                )
            return node

    namespace["_bitcast"] = bitcast
    exec(compile(text, "<existing-fragment-model-network>", "exec"), namespace)
    modeled = ast.unparse(
        ast.fix_missing_locations(Bitcasts().visit(ast.parse(source)))
    )
    return namespace["_simulate_fragment_warp_reduction"](
        modeled, inputs, outputs, blocks, threads, allow_lane_stores=True
    )
