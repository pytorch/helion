#!/usr/bin/env python3
"""Compare the code Helion generates for the pretuned kernels between two checkouts, on CPU.

A pretuned kernel's checked-in configs were measured with the code the
compiler generated for them at that time. A compiler or autotuner change that
alters that code alters a kernel nobody is looking at. This script finds such
kernels without a GPU:

    scripts/pretuned_codegen.py compare                      # what this checkout is based on, against it
    scripts/pretuned_codegen.py compare --base REV --kernels softmax,scale_mm_cute
    scripts/pretuned_codegen.py render --out DIR             # this checkout alone
    scripts/pretuned_codegen.py record --kernels softmax     # on the GPU the kernel is tuned for
    scripts/pretuned_codegen.py confirm                      # check the records against the CPU model again

``compare`` renders, in both checkouts, the source of every launch on record
and reports the launches that are not the same in both. The base is the
commit of ``origin/main`` that this checkout is based on, unless ``--base`` or
``--base-tree`` names another. The last line it prints starts with
``IDENTICAL``, ``DIFFERENT`` or ``INCOMPLETE``, and the exit status is 0, 1 or
2. The comparable launches matched, some differ, or the comparison was
incomplete. A selection for which neither checkout produces any source is
incomplete even when the errors match. The verdict flags coverage notes for
stale, partial and missing records. It measures neither numerical results nor
runtime performance. Above a ``DIFFERENT`` or ``INCOMPLETE``
verdict a ``NEXT:`` paragraph says what: a before/after measurement on the GPU
they are tuned for, or, where that GPU is not at hand, naming them in the pull
request, which leaves them to the nightly benchmark. A kernel that
the base does not register is new in this checkout: there is nothing to
compare it with, the last line names it, and its launches still have to
render. One that does not makes the comparison incomplete, unless its record
says that the launch does not render on CPU (``cpu_renders``, below).

A launch is the same in both checkouts when they render the same source for
it and the ``helion`` code that the device code is built from besides that
source is the same too: the modules that the source imports, the modules that
define what it imports from them, the modules of the functions that an
imported function calls (the Triton launcher behind
``helion.runtime.default_launcher``, which hands Triton its compile options),
and for a CuTe launch what the runtime keys its compiled kernel on
(``helion.runtime.cute.compile_cache``): the sources in that key, the module
that computes it and the modules that it imports, inside its functions as
well (the standalone launcher, which turns a launch's option string into the
options that the DSL compiles under). The key holds the launcher and every
host wrapper emitter for every CuTe kernel, because they write the
``@cute.jit`` wrapper: a change to one of them reaches every CuTe launch on
record. The report counts the launches whose source differs (``differ``) and
those with the same source over such code that differs (``modules``), and
names the modules. Comments and docstrings are not code here.

A launch on record is what a pretuned kernel's benchmark (``main()`` in
``pretuned_kernels/``, which the nightly run of ``pretuned_kernels/run.py``
calls) compiled on the hardware the kernel is tuned for: the kernel function,
the shape, dtype and layout of each argument (with the values of an integer
table that is small or has few runs of equal values, which host code may
read), which arguments are one tensor or share a storage, whether the kernel
was bound in inference mode, the ``HELION_*`` variables the benchmark set
around the launch, and the config. Workers discard shell overrides of
Helion settings and keep the nightly's external baseline paths
(``HELION_CUTLASS_GROUPED_GEMM_SOURCE`` and ``HELION_DEEPGEMM_ROOT``).
For a preset that a benchmark constructs
locally, the record stores its explicit settings, policy and the module
function it wraps. Wide integers in arguments named for pointers or
addresses become stable placeholders with the same low 12 bits. The
same applies to wide scalar addresses in Dist-MoE bindings. The record
also fingerprints each entry's JSON binding tables.
There is one launch for each bound kernel and config:
a sweep's later shapes that run a bound kernel again compile nothing new and
are not on record. ``record`` takes the launches from a run of ``main()`` on
that hardware and writes ``<name>.launches.<hardware>.json`` beside the
kernel's module; record again after changing a kernel, its benchmark or its
heuristic file. A record is of what the nightly benchmark launches, which
runs the kernels without ``HELION_BACKEND``: ``record`` refuses to run with
it set, since a kernel whose decorator names no backend would follow it to
another backend. The record keeps a digest of every file of the project that
the benchmark ran and of the heuristic files that the runtime may select for
its kernels beside them (``record`` refuses to run with
``HELION_HEURISTIC_DIR`` set, which has the runtime look elsewhere), and
``compare`` says when one has changed since or another such heuristic file
has appeared. Both sides of a comparison render the launches of this
checkout's records; the kernel's source is each side's own, so a kernel that
the change edits shows up as different, with a note that its files differ.

Renders run on a CPU model of the device (``helion._testing.cpu_render_target``
over ``helion._compiler.cute.target_facts``). Select the hardware whose records
to compare with ``--hardware b200`` (default) or ``--hardware gb300``.
Launches recorded on other hardware are not rendered. ``record`` checks the
model against the device: it keeps a digest of the source that the device
compiled for each launch and notes in the record whether the CPU render is
that source (``cpu_matches_device``), and of a launch without a CPU render
that it has none (``cpu_renders``). ``compare`` names the kernels with
launches for which it is not; there the comparison sees only what the model
shares with the device. ``confirm`` checks the records again, on CPU, after a
change to the model, in the checkout and the environment the records were
taken in: another compiler renders other source, and so does another torch
or Triton.

What a comparison does not see:

- what a launch is: which config a heuristic selects and which shapes share
  a bound kernel come from the record. The pretuned tests and the nightly
  benchmark cover both.
- ``helion`` code that reaches the device code by another way than those
  above: the calls of an imported function are followed one step, not
  further.
- a launch that does not render on CPU: a kernel whose host code requires
  tensors of the device refuses the CPU's. The report counts such a launch
  as failing in both checkouts alike.
- what a launch has besides what a record holds: a benchmark that changes
  its bound kernel before compiling (grouped_gemm_deepgemm enables the
  tcgen05 search on it), the values of a large table that has many runs.
  Such a launch renders unlike the device or fails, in both checkouts
  alike, and its record says so.
- kernels with no record, and kernels pretuned only for hardware without a
  CPU model. The report names both.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import contextlib
import dataclasses
import difflib
import functools
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import site
import subprocess
import sys
import tempfile
import threading
import traceback
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from unittest.mock import patch
import weakref

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Hashable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch
    from torch._guards import Source
    from torch._subclasses.meta_utils import MetaTensorDesc

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import CompiledConfig
    from helion.runtime.kernel import ConfigLike
    from helion.runtime.kernel import Kernel

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETUNED_DIR = "pretuned_kernels"


class Hardware(NamedTuple):
    """Hardware with a CPU model to render for."""

    # Its record in helion._compiler.cute.target_facts.
    facts: str
    # What follows the kernel's name in the names of its heuristic files.
    heuristics: str
    # torch.cuda.get_device_properties(...).regs_per_multiprocessor, which
    # caps a config's maxnreg.
    registers: int
    # The target that the CuTe DSL compiles for on it (CUTE_DSL_ARCH).
    arch: str


# By the alias that pretuned_kernels/run.py gives the hardware.
MODELLED_HARDWARE = {
    "b200": Hardware("B200", "cuda_sm100", 65536, "sm_100a"),
    "gb300": Hardware("GB300", "cuda_sm103", 65536, "sm_103a"),
}

# Integer and boolean tensors of at most this many elements are recorded with
# their values: host code may read a worklist or an index table when it binds.
_VALUE_ELEMENTS = 64

# A longer one, of at most this many elements, is recorded as runs of equal
# values when it has no more runs than that: a table that names a group for
# every row, which host code reads as well.
_RUN_ELEMENTS = 1 << 20

# A benchmark compiles the config it launches. More compiled-only configs
# than this for one binding are a search's candidates, not launches.
_SEARCH_CONFIGS = 8

# One kernel's renders; a megakernel takes minutes, a hang must not stall
# the comparison.
_RENDER_TIMEOUT = 3600

# The hexadecimal digits of a source digest that a record keeps.
_DIGEST = 16

# Whether each live bound kernel of a render was traced in inference mode:
# noted when it is made (``render_target``), read by ``render_launch``.
_TRACED_IN_INFERENCE: weakref.WeakKeyDictionary[BoundKernel, bool]
_TRACED_IN_INFERENCE = weakref.WeakKeyDictionary()

_ORIGIN_COMMENT = re.compile(r"^[ \t]*# src\[[^\n]*\n", re.MULTILINE)
_SOURCE_HASH = re.compile(r"(_helion_cute_source_hash = )'[0-9a-f]+'")


class Unsupported(Exception):
    """An argument that a launch record cannot describe."""


# ---------------------------------------------------------------------------
# Launch records
# ---------------------------------------------------------------------------


def launches_path(directory: Path, name: str, hardware: str) -> Path:
    return directory / f"{name}.launches.{hardware}.json"


def _default_strides(shape: Sequence[int]) -> list[int]:
    """The strides of a contiguous tensor of ``shape``."""
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * max(shape[i + 1], 1)
    return strides


def _walk_tensors(value: object) -> Iterator[torch.Tensor]:
    """The tensors of an argument, in the order ``describe`` meets them."""
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif type(value) in (tuple, list):
        for item in value:  # type: ignore[attr-defined]
            yield from _walk_tensors(item)
    elif type(value) is dict:
        for item in value.values():  # type: ignore[attr-defined]
            yield from _walk_tensors(item)


class _Sharing:
    """Which tensors of one launch's arguments are one object, and which
    share a storage: a binding is keyed on both, so a record keeps them."""

    def __init__(self, args: Sequence[object]) -> None:
        import torch

        distinct: list[torch.Tensor] = []
        repeated: list[torch.Tensor] = []
        for arg in args:
            for tensor in _walk_tensors(arg):
                if not any(tensor is seen for seen in distinct):
                    distinct.append(tensor)
                elif not any(tensor is seen for seen in repeated):
                    repeated.append(tensor)
        # Both numbered in the order of first appearance among the arguments.
        self._repeated = [t for t in distinct if any(t is r for r in repeated)]
        counts: dict[int, int] = {}
        for tensor in distinct:
            if tensor.layout == torch.strided:
                key = tensor.untyped_storage()._cdata
                counts[key] = counts.get(key, 0) + 1
        shared = (key for key, count in counts.items() if count > 1)
        self._storages = {key: number for number, key in enumerate(shared)}

    def of(self, tensor: torch.Tensor) -> dict[str, int]:
        item = {}
        for number, repeated in enumerate(self._repeated):
            if tensor is repeated:
                item["same"] = number
        storage = self._storages.get(tensor.untyped_storage()._cdata)
        if storage is not None:
            item["storage"] = storage
        return item


def describe(value: object, sharing: _Sharing | None = None) -> object:
    """The JSON form of one kernel argument: enough to bind the kernel again."""
    import torch

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"float": repr(value)}
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise Unsupported(f"a {value.layout} tensor")
        item: dict[str, object] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
        }
        # Not is_contiguous(): that ignores the stride of a dimension of size
        # one, which a kernel can still read.
        if list(value.stride()) != _default_strides(value.shape):
            item["stride"] = list(value.stride())
        if value.storage_offset():
            item["offset"] = value.storage_offset()
        integral = not (value.is_floating_point() or value.is_complex())
        if integral and 0 < value.numel() <= _VALUE_ELEMENTS:
            item["values"] = value.detach().cpu().contiguous().tolist()
        elif integral and value.numel() <= _RUN_ELEMENTS:
            # In row-major order: [value, how many times in a row].
            runs, counts = torch.unique_consecutive(
                value.detach().reshape(-1), return_counts=True
            )
            if 0 < runs.numel() <= _VALUE_ELEMENTS:
                item["runs"] = [
                    list(run)
                    for run in zip(runs.tolist(), counts.tolist(), strict=True)
                ]
        if sharing is not None:
            item.update(sharing.of(value))
        return item
    if isinstance(value, torch.dtype):
        return {"torch.dtype": str(value).removeprefix("torch.")}
    if type(value) is tuple:
        return {"tuple": [describe(v, sharing) for v in value]}
    if type(value) is list:
        return {"list": [describe(v, sharing) for v in value]}
    if type(value) is dict and all(isinstance(k, str) for k in value):
        return {"dict": {k: describe(v, sharing) for k, v in value.items()}}
    raise Unsupported(f"an argument of type {type(value).__qualname__}")


def describe_arguments(args: Sequence[object]) -> list[object]:
    """The arguments of one launch, with the tensors that are passed more
    than once (``same``) and those that share a storage (``storage``)."""
    sharing = _Sharing(args)
    return [describe(arg, sharing) for arg in args]


def _pointer_tokens(value: object, seen: dict[int, int]) -> object:
    """Replace process-specific addresses, preserving identity and low bits."""
    if isinstance(value, int) and abs(value) >= 1 << 32:
        return seen.setdefault(value, (1 << 32) + 4096 * len(seen) + value % 4096)
    if isinstance(value, list):
        return [_pointer_tokens(v, seen) for v in value]
    if isinstance(value, dict):
        if "shape" in value:
            # Do not rewrite dimensions, strides or run lengths.
            tensor = value.copy()
            if "values" in tensor:
                tensor["values"] = _pointer_tokens(tensor["values"], seen)
            if "runs" in tensor:
                tensor["runs"] = [
                    [_pointer_tokens(pointer, seen), count]
                    for pointer, count in tensor["runs"]
                ]
            return tensor
        return {k: _pointer_tokens(v, seen) for k, v in value.items()}
    return value


def _stable_arguments(
    names: Sequence[str], args: list[object], *, module: str = ""
) -> list[object]:
    """Keep ordinary wide integers intact outside the Dist-MoE binding format."""
    # helion.dist_moe._bindings.signature classifies every integer with
    # magnitude >= 2**32 as an address, including unnamed arena arguments.
    wide_addresses = module.startswith("helion.dist_moe.kernels.")
    addresses: dict[int, int] = {}
    result = args.copy()
    for i, (name, item) in enumerate(zip(names, args, strict=False)):
        if (wide_addresses and type(item) is int) or set(name.lower().split("_")) & {
            "address",
            "addresses",
            "pointer",
            "pointers",
            "ptr",
            "ptrs",
        }:
            result[i] = _pointer_tokens(item, addresses)
    return result


def _tensor_items(item: object) -> Iterator[dict[str, Any]]:
    if isinstance(item, dict):
        if "shape" in item:
            yield item
        for key in ("tuple", "list"):
            for value in item.get(key, ()):
                yield from _tensor_items(value)
        if "dict" in item:
            for value in item["dict"].values():
                yield from _tensor_items(value)


def _extent(item: Mapping[str, Any]) -> int:
    """The elements of its storage that a described tensor reaches."""
    shape = item["shape"]
    stride = item.get("stride", _default_strides(shape))
    if not all(shape):
        return item.get("offset", 0)
    reach = sum((n - 1) * s for n, s in zip(shape, stride, strict=True))
    return item.get("offset", 0) + reach + 1


class _Builder:
    """CPU tensors for one launch's descriptions. A storage is as large as
    its tensors reach and no larger: an expanded tensor allocates one row."""

    def __init__(self, items: Sequence[object]) -> None:
        import torch

        self._same: dict[int, torch.Tensor] = {}
        sizes: dict[int, int] = {}
        for item in items:
            for tensor in _tensor_items(item):
                if "storage" in tensor:
                    itemsize = getattr(torch, tensor["dtype"]).itemsize
                    size = _extent(tensor) * itemsize
                    key = tensor["storage"]
                    sizes[key] = max(sizes.get(key, 0), size)
        self._storages = {key: self._storage(size) for key, size in sizes.items()}

    @staticmethod
    def _storage(nbytes: int) -> torch.UntypedStorage:
        import torch

        return torch.zeros(nbytes, dtype=torch.uint8).untyped_storage()

    def tensor(self, item: Mapping[str, Any]) -> torch.Tensor:
        import torch

        if item.get("same") in self._same:
            return self._same[item["same"]]
        shape = item["shape"]
        dtype = getattr(torch, item["dtype"])
        stride = item.get("stride", _default_strides(shape))
        offset = item.get("offset", 0)
        if "storage" in item:
            storage = self._storages[item["storage"]]
        else:
            storage = self._storage(_extent(item) * dtype.itemsize)
        result = torch.empty(0, dtype=dtype).set_(storage, offset, shape, stride)
        if "values" in item or "runs" in item:
            if "values" in item:
                values = torch.tensor(item["values"], dtype=dtype)
            else:
                runs = torch.tensor([run for run, _count in item["runs"]], dtype=dtype)
                counts = torch.tensor([count for _run, count in item["runs"]])
                values = torch.repeat_interleave(runs, counts)
            # Through the storage: the elements of an expanded tensor share
            # memory, which a copy into the view refuses.
            flat = torch.empty(0, dtype=dtype)
            flat.set_(storage, 0, (storage.nbytes() // dtype.itemsize,), (1,))
            index = torch.full((), offset, dtype=torch.int64)
            for n, s in zip(shape, stride, strict=True):
                steps = torch.arange(n, dtype=torch.int64) * s
                index = index.unsqueeze(-1) + steps
            flat[index.reshape(-1)] = values.reshape(-1)
        if "same" in item:
            self._same[item["same"]] = result
        return result

    def build(self, item: object) -> object:
        import torch

        if not isinstance(item, dict):
            return item
        if "float" in item:
            return float(item["float"])
        if "torch.dtype" in item:
            return getattr(torch, item["torch.dtype"])
        if "tuple" in item:
            return tuple(self.build(v) for v in item["tuple"])
        if "list" in item:
            return [self.build(v) for v in item["list"]]
        if "dict" in item:
            return {k: self.build(v) for k, v in item["dict"].items()}
        return self.tensor(item)


def build_arguments(items: Sequence[object]) -> tuple[object, ...]:
    """CPU arguments with the properties that ``describe_arguments`` recorded."""
    builder = _Builder(items)
    return tuple(builder.build(item) for item in items)


def summarize(item: object) -> str:
    """One argument in a report: ``4096x256:float16``."""
    if not isinstance(item, dict):
        return repr(item)
    for key in ("tuple", "list"):
        if key in item:
            return "(" + ", ".join(summarize(v) for v in item[key]) + ")"
    if "dict" in item:
        return "{" + ", ".join(sorted(item["dict"])) + "}"
    if "shape" in item:
        size = "x".join(str(n) for n in item["shape"]) or "scalar"
        return f"{size}:{item['dtype']}"
    return str(next(iter(item.values())))


def read_launches(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def write_launches(path: Path, record: Mapping[str, object]) -> None:
    """One launch and one config a line, so that a record diffs by launch."""

    def rows(values: Iterable[object]) -> str:
        lines = [json.dumps(v, sort_keys=True) for v in values]
        return "[\n    " + ",\n    ".join(lines) + "\n  ]" if lines else "[]"

    parts = []
    for key, value in record.items():
        if key in ("configs", "launches", "skipped"):
            text = rows(value)  # pyrefly: ignore[bad-argument-type]
        else:
            text = json.dumps(value, sort_keys=True)
        parts.append(f"  {json.dumps(key)}: {text}")
    path.write_text("{\n" + ",\n".join(parts) + "\n}\n")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def heuristic_files(directory: Path, name: str, hardware: str) -> list[Path]:
    """The kernel's heuristic files for ``hardware``, by which it is pretuned
    for it (all of them for hardware without a model), and none of a sibling
    whose name starts with this one's (``<name>_bf16``)."""
    if hardware in MODELLED_HARDWARE:
        compute = re.escape(MODELLED_HARDWARE[hardware].heuristics)
    else:
        compute = "(cuda|rocm)_[0-9a-z]+"
    pattern = re.compile(rf"_helion_aot_{re.escape(name)}_{compute}\.py")
    return sorted(
        path
        for path in directory.glob("_helion_aot_*.py")
        if pattern.fullmatch(path.name)
    )


def heuristic_candidates(source: Path, hardware: str) -> list[Path]:
    """The heuristic files that the runtime may select on ``hardware`` for a
    kernel defined in ``source``. It looks beside the file that defines the
    kernel, under that file's name, for the device's compute capability and
    then for older ones of its kind (``find_heuristic_file`` of
    ``helion.autotuner.aot_cache``): the file of another capability may serve
    the kernel, and a new file may take the place of the one that does."""
    if hardware in MODELLED_HARDWARE:
        kind = re.escape(MODELLED_HARDWARE[hardware].heuristics.split("_")[0])
    else:
        kind = "(cuda|rocm)"
    pattern = re.compile(rf"_helion_aot_{re.escape(source.stem)}_{kind}_.+\.py")
    return sorted(
        path
        for path in source.parent.glob("_helion_aot_*.py")
        if pattern.fullmatch(path.name)
    )


def _interpreter_directories() -> set[Path]:
    """Where the running interpreter, the one that its environment is made
    from, and their packages are installed."""
    directories = {sys.prefix, sys.exec_prefix, *site.getsitepackages()}
    directories |= {sys.base_prefix, sys.base_exec_prefix}
    return {Path(directory).resolve() for directory in directories}


def project_files(tree: Path, paths: Iterable[Path]) -> set[Path]:
    """Those of ``paths`` that are the project's: files that git tracks, or
    new ones that it does not ignore, outside the directories of the running
    interpreter. The packages of a virtual environment inside the checkout
    are no part of a record, whether or not something ignores it (the one
    that ``python -m venv`` makes before Python 3.13 ignores nothing)."""
    installed = [
        directory
        for directory in _interpreter_directories()
        if directory != tree and directory.is_relative_to(tree)
    ]
    names = sorted(
        path.relative_to(tree).as_posix()
        for path in paths
        if not any(path.is_relative_to(directory) for directory in installed)
    )
    if not names:
        return set()
    command = ["git", "-C", str(tree), "ls-files", "-z", "--cached", "--others"]
    listed = subprocess.run(
        [*command, "--exclude-standard", "--", *names],
        check=True,
        capture_output=True,
        text=True,
    )
    return {tree / name for name in listed.stdout.split("\0") if name}


def file_digests(tree: Path, paths: Iterable[str]) -> dict[str, str]:
    """The content digest of each of ``paths`` that is a file of ``tree``."""
    return {
        path: _sha256((tree / path).read_bytes())
        for path in sorted(paths)
        if (tree / path).is_file()
    }


def _kernel_sources(
    tree: Path, name: str, launches: Sequence[Mapping[str, Any]]
) -> set[Path]:
    """The files that define the registered kernel and every kernel that its
    benchmark launched."""
    sources = {tree / launch["function"][0] for launch in launches}
    sources.add(_kernel_directory(tree, name) / f"{name}.py")
    return sources


def _binding_tables(tree: Path, name: str) -> Iterator[Path]:
    """The preset tables an entry such as Dist-MoE reads outside Python."""
    yield from (_kernel_directory(tree, name) / "bindings").glob("*.json")


def benchmark_files(
    tree: Path, name: str, launches: Sequence[Mapping[str, Any]], hardware: str
) -> list[str]:
    """The files of the checkout that a benchmark's launches come from, when
    called in the process that ran it: the project's modules that it imported
    from outside the compiler (its own, the sweep it shares, a kernel it
    borrows from another module), and for the registered kernel and every
    kernel it launched the file that defines it and the heuristic files that
    the runtime may select for it. A record is out of date when one changes
    (``out_of_date``)."""
    tree = tree.resolve()
    excluded = {Path(__file__).resolve(), tree / PRETUNED_DIR / "run.py"}
    imported = set()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str):
            continue
        source = Path(file).resolve()
        if (
            source.is_relative_to(tree)
            and not source.is_relative_to(tree / "helion")
            and source not in excluded
        ):
            imported.add(source)
    paths = project_files(tree, imported)
    paths.update(_binding_tables(tree, name))
    for source in _kernel_sources(tree, name, launches):
        paths.add(source)
        paths.update(heuristic_candidates(source, hardware))
    return sorted(p.relative_to(tree).as_posix() for p in paths if p.is_file())


def out_of_date(tree: Path, record: Mapping[str, Any]) -> bool:
    """Whether a file that ``record`` was taken from has changed or is gone,
    or a heuristic file has appeared that the runtime may select instead of
    the one that served a kernel when it was recorded."""
    files = record["files"]
    if files != file_digests(tree, files):
        return True
    if any(
        path.relative_to(tree).as_posix() not in files
        for path in _binding_tables(tree, record["kernel"])
    ):
        return True
    sources = _kernel_sources(tree, record["kernel"], record["launches"])
    return any(
        candidate.relative_to(tree).as_posix() not in files
        for source in sources
        for candidate in heuristic_candidates(source, record["hardware"])
    )


def _load_runner(tree: Path) -> types.ModuleType:
    """``pretuned_kernels/run.py`` of ``tree``: the registry and its loader."""
    path = tree / PRETUNED_DIR / "run.py"
    spec = importlib.util.spec_from_file_location("_helion_pretuned_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _registered(tree: Path) -> list[str]:
    """The names in ``KERNELS`` of ``pretuned_kernels/run.py``, read from its
    source: the driver of a comparison imports neither torch nor helion."""
    source = (tree / PRETUNED_DIR / "run.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "KERNELS" for t in targets):
            assert node.value is not None, "KERNELS has no value"
            return list(ast.literal_eval(node.value))
    raise AssertionError("pretuned_kernels/run.py defines no KERNELS list")


def _kernel_directory(tree: Path, name: str) -> Path:
    """``_kernel_directory`` of ``pretuned_kernels/run.py``, for ``tree``."""
    root = tree / PRETUNED_DIR
    if (root / "megakernels" / name).is_dir():
        return root / "megakernels" / name
    family = sorted((root / "megakernels").glob(f"*/{name}.py"))
    return family[0].parent if family else root / name


def recorded_kernels(tree: Path, hardware: str) -> dict[str, Path]:
    """Kernel name to launch record, for every record of ``hardware``."""
    suffix = f".launches.{hardware}.json"
    return {
        path.name.removesuffix(suffix): path
        for path in sorted((tree / PRETUNED_DIR).rglob(f"*{suffix}"))
    }


# ---------------------------------------------------------------------------
# record: the launches of a benchmark, on its hardware
# ---------------------------------------------------------------------------


class Recorder:
    """The launches that a benchmark compiles while ``installed`` is active.

    A launch is a binding (the kernel and the description of the arguments it
    was bound with) and a config compiled for it. Nothing here keeps a bound
    kernel alive: a kernel that binds afresh on every call makes thousands.
    """

    def __init__(self, tree: Path) -> None:
        self.tree = tree.resolve()
        # Launches by their JSON text, in the order the benchmark made them:
        # configs it set to run, and configs it compiled without setting.
        self._set: dict[str, dict[str, Any]] = {}
        self._compiled: dict[str, dict[str, dict[str, Any]]] = {}
        self._configs: list[object] = []
        self._config_ids: dict[Hashable, int] = {}
        self._factories: weakref.WeakKeyDictionary[Kernel, dict[str, Any]]
        self._factories = weakref.WeakKeyDictionary()
        self._skipped: dict[str, str] = {}
        # Kernels stay referenced so that an id names one kernel.
        self._addresses: dict[int, tuple[object, tuple[str, str, str] | str]] = {}
        # What each live bound kernel was bound with: a description of its
        # arguments, or why they have none.
        self._args: weakref.WeakKeyDictionary[object, list[object] | str]
        self._args = weakref.WeakKeyDictionary()
        # The live bound kernels that were bound in inference mode.
        self._inference: weakref.WeakSet[object] = weakref.WeakSet()
        # The source that the device compiled for a launch, as a digest.
        self._sources: dict[str, str] = {}
        # Per thread, the bound kernels with a compile in progress and the
        # source rendered for each.
        self._compiling = threading.local()
        # A benchmark may set HELION_* variables around its launches.
        self._environment = _helion_environment()

    def _address(self, kernel: object) -> tuple[str, str, str] | str:
        if id(kernel) not in self._addresses:
            address = _function_address(kernel, self.tree)
            self._addresses[id(kernel)] = (kernel, address)
        return self._addresses[id(kernel)][1]

    def bind(self, bound: object, args: Sequence[object]) -> None:
        """A bound kernel was made from ``args``."""
        import torch

        try:
            self._args[bound] = describe_arguments(args)
        except Unsupported as e:
            # A traceback keeps this frame, the bound kernel and its tensors alive.
            self._args[bound] = str(e)
        if torch.is_inference_mode_enabled():
            self._inference.add(bound)

    def compile(
        self,
        bound: BoundKernel,
        config: object,
        *,
        launched: bool,
        source: str | None = None,
    ) -> None:
        """``bound`` compiled ``config``, to run it (``launched``) or not, from
        ``source`` (``None`` when it had compiled the config before)."""
        from helion.runtime.config import Config
        from helion.runtime.config import _config_key
        from helion.runtime.kernel import Kernel

        address = self._address(bound.kernel)
        args = self._args.get(bound)
        factory = None
        if isinstance(address, str):
            kernel = bound.kernel
            if not isinstance(kernel, Kernel) or kernel not in self._factories:
                reason = "the kernel is not a global of a module in this checkout"
                self._skipped.setdefault(address, reason)
                return
            try:
                address, factory = _factory_call(
                    kernel, self._factories[kernel], self.tree
                )
            except Unsupported as error:
                self._skipped.setdefault(address, str(error))
                return
        file, module, name = address
        if args is None:
            reason = "bound before the recording started"
            self._skipped.setdefault(f"{file}::{name}", reason)
            return
        if isinstance(args, str):
            self._skipped.setdefault(f"{file}::{name}", f"takes {args}")
            return
        if isinstance(bound.kernel, Kernel):
            args = _stable_arguments(
                list(bound.kernel.signature.parameters),
                args,
                module=bound.kernel.fn.__module__,
            )
        # Match the compilation cache. Python equality collapses True, 1
        # and 1.0, as well as positive and negative floating point zero.
        plain = _plain_config(config)
        identity = _config_key(Config.from_dict(plain))
        number = self._config_ids.setdefault(identity, len(self._configs))
        if number == len(self._configs):
            self._configs.append(plain)
        launch: dict[str, object] = {
            "function": [file, name],
            "module": module,
            "backend": bound.env.backend.name,
            "args": args,
            "config": number,
        }
        if factory is not None:
            launch["factory"] = factory
        if bound in self._inference:
            # A kernel traces otherwise over the tensors of inference mode:
            # a value that is a view is named after its variable there.
            launch["inference"] = True
        now = _helion_environment()
        changes: dict[str, str | None] = {
            variable: value
            for variable, value in now.items()
            if self._environment.get(variable) != value
        }
        changes.update(dict.fromkeys(self._environment.keys() - now.keys()))
        if changes:
            launch["env"] = changes
        key = json.dumps(launch, sort_keys=True)
        if source is not None:
            self._sources.setdefault(key, source_digest(source)[:_DIGEST])
        if launched:
            self._set.setdefault(key, launch)
        else:
            binding = json.dumps([file, name, args], sort_keys=True)
            self._compiled.setdefault(binding, {}).setdefault(key, launch)

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        import helion
        from helion.runtime.kernel import BoundKernel
        from helion.runtime.kernel import Kernel

        init = BoundKernel.__init__
        install_config = BoundKernel._install_config
        compile_config = BoundKernel.compile_config
        to_code = BoundKernel.to_code
        recorder = self
        state = self._compiling
        make_kernel: Callable[..., object] = helion.kernel

        @functools.wraps(make_kernel)
        def recording_kernel(*args: object, **kwargs: object) -> object:
            kernel = make_kernel(*args, **kwargs)
            if isinstance(kernel, Kernel) and kwargs.get("config") is not None:
                # A benchmark can create the preset lazily or inside main().
                # Keep just the arguments it passed, never process defaults.
                recorder._factories[kernel] = {
                    k: v for k, v in kwargs.items() if k not in ("fn", "config")
                }
            return kernel

        def recording_init(
            bound: BoundKernel,
            kernel: Kernel,
            args: tuple[object, ...],
            **kwargs: object,
        ) -> None:
            init(bound, kernel, args, **kwargs)  # pyrefly: ignore[bad-argument-type]
            # Binding fills in defaults, including matmul's identity epilogue.
            # Replay can supply trailing function defaults from the kernel
            # itself. Never substitute a user-provided function.
            while args and isinstance(args[-1], types.FunctionType):
                param = tuple(kernel.signature.parameters.values())[len(args) - 1]
                if args[-1] is not param.default:
                    break
                args = args[:-1]
            recorder.bind(bound, args)

        @contextlib.contextmanager
        def compiling(
            bound: BoundKernel, config: ConfigLike | None, launched: bool
        ) -> Iterator[None]:
            """Record a compile that succeeds, with the source rendered for
            it. A config that is set compiles inside: one launch, not two."""
            active = state.__dict__.setdefault("active", {})
            outermost = id(bound) not in active
            if outermost:
                active[id(bound)] = None
            try:
                yield
            except BaseException:
                if outermost:
                    del active[id(bound)]
                raise
            if outermost:
                source = active.pop(id(bound))
                if config is None:
                    # compile_config() alone compiles the implicit config.
                    config = bound._require_implicit_config()
                recorder.compile(bound, config, launched=launched, source=source)

        def recording_install_config(
            bound: BoundKernel, config: ConfigLike, **kwargs: bool
        ) -> None:
            with compiling(bound, config, True):
                install_config(bound, config, **kwargs)

        def recording_compile_config(
            bound: BoundKernel, config: ConfigLike | None = None, **kwargs: bool
        ) -> CompiledConfig:
            with compiling(bound, config, False):
                return compile_config(bound, config, **kwargs)

        def recording_to_code(
            bound: BoundKernel, config: ConfigLike | None = None, **kwargs: object
        ) -> str:
            code = to_code(bound, config, **kwargs)  # pyrefly: ignore[bad-argument-type]
            active = state.__dict__.setdefault("active", {})
            if id(bound) in active:
                active[id(bound)] = code
            return code

        with (
            patch.object(helion, "kernel", recording_kernel),
            patch.object(BoundKernel, "__init__", recording_init),
            patch.object(BoundKernel, "_install_config", recording_install_config),
            patch.object(BoundKernel, "compile_config", recording_compile_config),
            patch.object(BoundKernel, "to_code", recording_to_code),
        ):
            yield

    def result(
        self,
    ) -> tuple[list[dict[str, Any]], list[object], list[dict[str, str]]]:
        """``(launches, configs, skipped)``, the configs numbered as used."""
        launches = dict(self._set)
        skipped = dict(self._skipped)
        for compiled in self._compiled.values():
            extra = {k: v for k, v in compiled.items() if k not in launches}
            if len(extra) > _SEARCH_CONFIGS:
                name = "::".join(next(iter(extra.values()))["function"])
                skipped.setdefault(
                    name,
                    f"{len(extra)} configs compiled for one binding without "
                    "being set to run: a search, not a benchmark's launches",
                )
            else:
                launches.update(extra)
        configs: list[object] = []
        renumber: dict[int, int] = {}
        rows = []
        for key, launch in launches.items():
            index = launch["config"]
            if index not in renumber:
                renumber[index] = len(configs)
                configs.append(self._configs[index])
            row = {**launch, "config": renumber[index]}
            if key in self._sources:
                row["device_source"] = self._sources[key]
            rows.append(row)
        notes = [{"function": name, "reason": why} for name, why in skipped.items()]
        return rows, configs, notes


def _helion_environment() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.startswith("HELION_")}


@contextlib.contextmanager
def launch_environment(changes: Mapping[str, str | None]) -> Iterator[None]:
    """The ``HELION_*`` variables that a benchmark set (or, ``None``, unset)
    around a launch."""
    with patch.dict(os.environ):
        for name, value in changes.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield


def _plain_config(config: object) -> dict[str, Any]:
    """A config as its caller gave it, before this checkout normalized it."""
    from helion.runtime.config import Config

    if isinstance(config, Config):
        return json.loads(config.to_json())
    if isinstance(config, dict):
        return json.loads(json.dumps(config))
    # A structural envelope: the policy is the kernel's, the config is this.
    return json.loads(config.config.to_json())  # type: ignore[attr-defined]


def _function_address(kernel: object, tree: Path) -> tuple[str, str, str] | str:
    """``(file in the checkout, module name, global name)`` of a kernel, or
    its bare name when no module of the checkout holds it as a global. The
    module name is the one it was imported under: generated source imports
    the kernel's module by that name."""
    fn = kernel.fn  # type: ignore[attr-defined]
    candidates = [fn.__globals__]
    candidates += [vars(m) for m in list(sys.modules.values()) if m is not None]
    for scope in candidates:
        file = scope.get("__file__")
        module = scope.get("__name__")
        if not isinstance(file, str) or not isinstance(module, str):
            continue
        path = Path(file).resolve()
        if not path.is_relative_to(tree):
            continue
        for name, value in list(scope.items()):
            if value is kernel:
                return path.relative_to(tree).as_posix(), module, name
    return str(fn.__qualname__)


def _factory_call(
    kernel: Kernel, options: dict[str, Any], tree: Path
) -> tuple[tuple[str, str, str], dict[str, Any]]:
    """Describe a fixed preset created from a module-level Python function.

    The function can itself be a decorated kernel. A local closure has no
    stable name, so leave it in the list of skipped launches.
    """
    from helion.runtime.kernel import Kernel

    fn = kernel.fn
    module = fn.__globals__
    source = module.get("__file__")
    original = module.get(fn.__name__)
    if isinstance(original, Kernel):
        original = original.fn
    if (
        original is not fn
        or not source
        or not Path(source).resolve().is_relative_to(tree)
    ):
        raise Unsupported("preset function is not a global in this checkout")
    path = Path(source).resolve().relative_to(tree).as_posix()
    values = options.copy()
    if key := values.get("key"):
        if (
            not isinstance(key, types.FunctionType)
            or module.get(key.__name__) is not key
        ):
            raise Unsupported("preset key is not a global of the kernel module")
        values["key"] = key.__name__
    if "ref_mode" in values:
        values["ref_mode"] = kernel.settings.ref_mode.value
    if "ignore_warnings" in values:
        import helion.exc

        warnings = values["ignore_warnings"]
        if not isinstance(warnings, (list, tuple)) or not all(
            isinstance(cls, type) and getattr(helion.exc, cls.__name__, None) is cls
            for cls in warnings
        ):
            raise Unsupported("preset warnings are not Helion warning classes")
        values["ignore_warnings"] = [cls.__name__ for cls in warnings]
    policy = kernel.cute_structural_policy
    values["cute_structural_policy"] = policy.to_dict() if policy is not None else None
    try:
        if json.loads(json.dumps(values, allow_nan=False)) != values:
            raise Unsupported("preset settings do not round-trip through JSON")
    except (TypeError, ValueError) as error:
        raise Unsupported("preset settings are not JSON values") from error
    return (path, module["__name__"], fn.__name__), values


def _rebuild_kernel(
    module: types.ModuleType,
    name: str,
    options: Mapping[str, Any],
    config: Mapping[str, object],
) -> Kernel:
    """Reapply the saved settings and structural policy to the local source."""
    import helion
    from helion.runtime.kernel import Kernel
    from helion.runtime.ref_mode import RefMode

    fn = getattr(module, name)
    if isinstance(fn, Kernel):
        fn = fn.fn
    values = dict(options)
    if key := values.get("key"):
        values["key"] = getattr(module, key)
    if "ref_mode" in values:
        values["ref_mode"] = RefMode(values["ref_mode"])
    if "ignore_warnings" in values:
        values["ignore_warnings"] = [
            getattr(helion.exc, key) for key in values["ignore_warnings"]
        ]
    if policy := values.get("cute_structural_policy"):
        values["cute_structural_policy"] = helion.CuteStructuralPolicy.from_dict(policy)
    return helion.kernel(fn, config=helion.Config.from_dict(config), **values)


def record_kernel(name: str, tree: Path, hardware: str) -> dict[str, object]:
    """Run one kernel's benchmark and return its launch record."""
    runner = _load_runner(tree)
    recorder = Recorder(tree)
    error = None
    with recorder.installed():
        try:
            module = runner._import_kernel_module(name)
            module.main(verbose=False)
        except (Exception, SystemExit) as e:  # the launches so far are a record
            traceback.print_exc()
            error = f"{type(e).__name__}: {e}"
    launches, configs, skipped = recorder.result()
    record: dict[str, Any] = {"kernel": name, "hardware": hardware}
    record["files"] = file_digests(
        tree, benchmark_files(tree, name, launches, hardware)
    )
    if error is not None:
        record["incomplete"] = error
    record.update(configs=configs, launches=launches, skipped=skipped)
    return record


def cmd_record(args: argparse.Namespace) -> int:
    # HEURISTIC_DIR_ENV of helion.autotuner.aot_cache: the runtime looks
    # there before it looks beside the kernel.
    if "HELION_HEURISTIC_DIR" in os.environ:
        raise SystemExit(
            "unset HELION_HEURISTIC_DIR: a record holds the launches that the "
            "heuristic files beside the kernels select, and names those files"
        )
    # The nightly benchmark sets no backend, and a comparison renders a
    # record's launches without one: under HELION_BACKEND a kernel whose
    # decorator names no backend is launched on another backend than both.
    if os.environ.get("HELION_BACKEND"):
        raise SystemExit(
            "unset HELION_BACKEND: a record holds what the nightly benchmark "
            "launches, and that runs the kernels without it (env -u "
            "HELION_BACKEND python scripts/pretuned_codegen.py record ...)"
        )
    sys.path.insert(0, str(REPO_ROOT))
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("record needs the GPU that the kernels are tuned for")
    runner = _load_runner(REPO_ROOT)
    compute = runner._compute_capability()
    hardware = runner._HARDWARE_BY_COMPUTE.get(compute, compute)
    names = runner.parse_kernel_names(args.kernels) if args.kernels else runner.KERNELS
    status = 0
    for name in names:
        if name not in runner.KERNELS:
            raise SystemExit(f"{name} is not in KERNELS of pretuned_kernels/run.py")
        supported = sorted(runner._supported_hardware(name))
        if hardware not in supported:
            print(f"{name}: skipped, pretuned for {supported}, not for {hardware}")
            continue
        path = launches_path(runner._kernel_directory(name), name, hardware)
        # A process of its own: a benchmark that crashes costs only its record.
        command = [sys.executable, __file__, "_record-kernel", name, hardware]
        result = subprocess.run(
            command, check=False, cwd=REPO_ROOT, env=_environment(REPO_ROOT)
        )
        if result.returncode != 0:
            print(f"{name}: no record written (exit status {result.returncode})")
            status = 2
            continue
        error = confirm_on_cpu(path) if hardware in MODELLED_HARDWARE else None
        record = read_launches(path)
        launches = record["launches"]
        notes = [f"{len(launches)} launches"]
        if error is not None:
            notes.append(f"not checked against the device on CPU: {error}")
            status = 2
        elif hardware in MODELLED_HARDWARE:
            confirmed = sum(launch["cpu_matches_device"] for launch in launches)
            notes.append(f"{confirmed} render on CPU the source the device compiled")
        if record["skipped"]:
            notes.append(f"{len(record['skipped'])} functions not recorded")
        if "incomplete" in record:
            notes.append(f"main() stopped: {record['incomplete']}")
            status = max(status, 1)
        print(f"{name}: {', '.join(notes)} -> {path.relative_to(REPO_ROOT)}")
        for item in record["skipped"]:
            print(f"    not recorded: {item['function']}: {item['reason']}")
    return status


def confirm_on_cpu(path: Path) -> str | None:
    """Render a record on CPU and note for each launch whether the render is
    the source that the device compiled (``cpu_matches_device``), by the
    digest the record keeps of it (``device_source``). Where it is not, the
    CPU model departs from the device, and a comparison sees only the part
    of the launch that the two share. A launch that does not render at all
    is noted as such (``cpu_renders``): a comparison excuses that failure of
    a new kernel's launch, and no other. The answer is that of the checkout
    and the environment the record was taken in: another compiler, torch or
    Triton renders other source than the device compiled then, which would
    read here as a departure of the model. Returns why the record could not
    be rendered, and then leaves it as it was."""
    record = read_launches(path)
    name = record["kernel"]
    with tempfile.TemporaryDirectory(prefix="pretuned-codegen-") as scratch:
        indexes = render_tree(
            REPO_ROOT,
            {name: path},
            Path(scratch),
            jobs=1,
            python=sys.executable,
            announce=lambda _line: None,
        )
    if "error" in indexes[name]:
        return indexes[name]["error"]
    rows = {row["id"]: row for row in indexes[name]["launches"]}
    for number, launch in enumerate(record["launches"]):
        rendered = rows.get(f"{number:04d}", {}).get("sha256", "")
        launch["cpu_matches_device"] = rendered[:_DIGEST] == launch.get(
            "device_source", "no source"
        )
        if rendered:
            launch.pop("cpu_renders", None)
        else:
            launch["cpu_renders"] = False
    write_launches(path, record)
    return None


def cmd_confirm(args: argparse.Namespace) -> int:
    records = _select(recorded_kernels(REPO_ROOT, args.hardware), args.kernels)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        errors = list(pool.map(confirm_on_cpu, records.values()))
    for (name, path), error in zip(records.items(), errors, strict=True):
        if error is not None:
            print(f"{name}: not checked, its record is as it was: {error}")
            continue
        launches = read_launches(path)["launches"]
        confirmed = sum(launch["cpu_matches_device"] for launch in launches)
        print(
            f"{name}: {confirmed} of {len(launches)} launches render on CPU "
            "the source the device compiled"
        )
    return 2 if any(error is not None for error in errors) else 0


def cmd_record_kernel(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    record = record_kernel(args.name, REPO_ROOT, args.hardware)
    if not record["launches"]:
        # Nothing to render. A record from an earlier run stays as it is.
        why = record.get("incomplete", "main() compiled no kernel")
        print(f"{args.name}: no launch to record: {why}")
        for item in record["skipped"]:
            print(f"    not recorded: {item['function']}: {item['reason']}")
        return 1
    directory = _kernel_directory(REPO_ROOT, args.name)
    write_launches(launches_path(directory, args.name, args.hardware), record)
    return 0


# ---------------------------------------------------------------------------
# render: the source of every launch on record, on CPU
# ---------------------------------------------------------------------------


def normalize_source(code: str) -> str:
    """Drop what is not generated code: the ``# src[...]`` lines that quote
    the kernel's source and the hash of its file that CuTe modules embed."""
    return _SOURCE_HASH.sub(r"\1'<hash>'", _ORIGIN_COMMENT.sub("", code))


def source_digest(code: str) -> str:
    """The digest by which two renders of a launch are the same source."""
    return _sha256(normalize_source(code).encode())


def helion_imports(code: str, package: str | None = None) -> list[str]:
    """The ``helion`` modules that source imports, wherever in it (inside a
    function as well): generated source, or the source of a module of
    ``package``, whose relative imports are then resolved."""
    modules = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                if package is None:
                    continue
                relative = "." * node.level + module
                module = importlib.util.resolve_name(relative, package)
            modules.add(module)
            modules.update(f"{module}.{alias.name}" for alias in node.names)
    return sorted(m for m in modules if m == "helion" or m.startswith("helion."))


def module_file(tree: Path, module: str) -> Path | None:
    """The file of a ``helion`` module in ``tree``, if the name is a module."""
    base = tree.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def code_digest(source: str) -> str:
    """A digest of a module's code: comments and docstrings do not count."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body[0] = ast.Pass()
    return _sha256(ast.dump(tree).encode())


def registered_module(name: str) -> str:
    """The name under which ``pretuned_kernels/run.py`` imports a kernel's
    module."""
    return f"_helion_pretuned_run_{name}"


def import_module_as(tree: Path, file: str, module_name: str) -> types.ModuleType:
    """The module of ``file`` in ``tree`` under the name the benchmark gave
    it, imported the way that name says it was: as a package path from the
    directory the name is relative to, or else by its path under a private
    name, registered before it runs (as ``pretuned_kernels/run.py`` does)."""
    tree = tree.resolve()
    path = (tree / file).resolve()
    assert path.is_relative_to(tree), f"{file} is outside the checkout"

    def checked(module: types.ModuleType) -> types.ModuleType:
        loaded = getattr(module, "__file__", None)
        assert isinstance(loaded, str) and Path(loaded).resolve() == path, (
            f"module {module_name} is {loaded}, not {path}"
        )
        return module

    if module_name in sys.modules:
        return checked(sys.modules[module_name])
    parts = tuple(module_name.split("."))
    stem = path.with_suffix("").parts
    if stem[-len(parts) :] == parts:
        root = str(Path(*stem[: -len(parts)]))
        if root not in sys.path:
            sys.path.insert(0, root)
        return checked(importlib.import_module(module_name))
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def render_target(hardware: str) -> Iterator[None]:
    """Source generation on CPU for the modelled device."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    from helion import _compat
    from helion import _hardware
    from helion import runtime
    from helion._compiler.backend import Backend
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.cute import mma_support
    from helion._compiler.cute import target_facts
    from helion._compiler.cute.backend import CuteBackend
    from helion._testing import cpu_render_target
    from helion._testing import default_cute_mma_support
    from helion.autotuner import aot_cache
    from helion.autotuner import config_spec
    from helion.runtime.triton.launcher import cluster_workers

    # The module: ``helion.runtime.kernel`` names the decorator.
    bound_kernels = importlib.import_module("helion.runtime.kernel")
    make_bound_kernel = bound_kernels.BoundKernel.__init__
    model = MODELLED_HARDWARE[hardware]
    facts = getattr(target_facts, model.facts)
    descriptors = _compat.triton_is_available() and _triton_has_tensor_descriptors()
    to_fake_tensor = CompileEnvironment._to_fake_tensor
    device = torch.device("cuda:0")

    def num_sm(
        device: torch.device, *, reserved_sms: int = 0, cluster_size: int = 1
    ) -> int:
        """``helion.runtime.triton.launcher.get_num_sm`` over the model's SMs:
        the helper answers with all of them, whatever a kernel reserves. How
        many SMs clusters keep resident is the device's to say; the model
        takes every one."""
        sms = facts.num_sm
        if reserved_sms > 0:
            sms = max(sms - reserved_sms, 1)
        if cluster_size > 1:
            workers = cluster_workers(sms, facts.num_sm, cluster_size, reserved_sms)
            sms = max(workers, cluster_size)
        return sms

    def device_input(
        env: CompileEnvironment, tensor: torch.Tensor, source: Source
    ) -> torch.Tensor:
        """An input as the device gives it to the compiler. Of a dynamic-shape
        kernel it is the fake tensor that torch's converter makes for the
        argument, one per tensor and with the views it has: the converter
        builds it for the device when the argument is described as on it.
        One thing the converter asks the argument itself: a 0-D integer or
        float64 argument on the CPU gets a symbol for its value in the shape
        environment, which the tensor then answers ``item()`` with, and an
        argument on the device gets neither. A converter that exports gives
        none. Both changes are to this environment's converter, for this
        input."""
        converter = env.fake_mode.fake_tensor_converter
        describer = converter.meta_converter.describer
        describe_tensor = describer.describe_tensor

        def described_on_device(
            tensor: torch.Tensor, **options: bool
        ) -> MetaTensorDesc[torch.Tensor]:
            description = describe_tensor(tensor, **options)
            if description.device.type == "cpu":
                description = dataclasses.replace(description, device=device)
            return description

        with (
            patch.object(describer, "describe_tensor", described_on_device),
            patch.object(converter, "export", True),
        ):
            return to_fake_tensor(env, tensor, source)

    def traced_bound_kernel(
        bound: BoundKernel,
        kernel: Kernel,
        args: tuple[object, ...],
        **options: object,
    ) -> None:
        """A bound kernel is traced when it is made: note in which mode."""
        make_bound_kernel(bound, kernel, args, **options)  # pyrefly: ignore[bad-argument-type]
        _TRACED_IN_INFERENCE[bound] = torch.is_inference_mode_enabled()

    def fresh_device_input(backend: Backend, tensor: torch.Tensor) -> torch.Tensor:
        """The backend's hook on the tensor that ``_to_fake_tensor`` made. A
        static-shape kernel gets a new tensor for every argument, made on
        the argument's device: here it is made again for the device, so that
        it has the device's dispatch keys and not only its name."""
        assert isinstance(tensor, FakeTensor)
        if tensor.device == device:
            return tensor
        with torch._C._DisableTorchDispatch():
            # View the converter's meta storage so that proof probes keep
            # their symbolic storage offset.
            meta = tensor.as_strided(
                tensor.shape, tensor.stride(), tensor.storage_offset()
            )
        return FakeTensor(tensor.fake_mode, meta, device)

    with contextlib.ExitStack() as stack:
        # Without the CuTe DSL, the record that the suite's CPU renders use.
        atoms = default_cute_mma_support()
        if importlib.util.find_spec("cutlass") is not None:
            from cutlass.cutlass_dsl import CuTeDSL

            # CUTLASS 4.4 stores arch directly. Newer versions use a property
            # whose getter can probe CUDA. Patch the stored value in both.
            env = CuTeDSL._get_dsl().envar
            field = "arch" if "arch" in vars(env) else "_arch"
            stack.enter_context(patch.object(env, field, model.arch))
            warp = mma_support._probe_warp_f16bf16()
            tcgen05 = mma_support._probe_tcgen05_f16bf16()
            atoms = default_cute_mma_support(
                supported_impls=mma_support.CuteMmaSupport(
                    True, warp, tcgen05
                ).supported_impls,
                warp_f16bf16=warp,
                tcgen05_f16bf16=tcgen05,
                tcgen05_f8=mma_support._probe_tcgen05_f8()[0],
                tcgen05_tf32=mma_support._probe_tcgen05_tf32(),
            )
        stack.enter_context(
            cpu_render_target(
                facts, mma_support=atoms, fake_device_sm_count=facts.num_sm
            )
        )
        # The AOT key function binds this probe by name at import time.
        stack.enter_context(
            patch.object(aot_cache, "get_hardware_info", _hardware.get_hardware_info)
        )
        # The helper answers which device a kernel's arguments are on with a
        # mock, and a mock keeps the arguments of every call: the tensors of
        # every launch would stay until the kernel's last render. A function
        # keeps none.
        stack.enter_context(
            patch.object(
                bound_kernels, "_find_device", lambda *_args, **_options: device
            )
        )
        stack.enter_context(
            patch.object(bound_kernels.BoundKernel, "__init__", traced_bound_kernel)
        )
        # A kernel's inputs are traced as tensors of the device, whatever its
        # backend: a kernel that mixes them with tensors it makes on its
        # device does not trace otherwise, and lowerings that differ by
        # device would take the CPU's. Each input is the tensor that a bind
        # on the device makes (``device_input``, ``fresh_device_input``).
        # This is done here for every backend, and not left to the helper
        # (which does it for CuTe): the base of a comparison brings its own
        # helper, and an older one renders a CuTe launch unlike the device
        # (a tensor passed twice as two inputs: sizes named otherwise,
        # parameters in another order, dimensions of size one specialized).
        stack.enter_context(
            patch.object(CompileEnvironment, "_to_fake_tensor", device_input)
        )
        for backend in (Backend, CuteBackend):
            stack.enter_context(
                patch.object(backend, "normalize_input_fake_tensor", fresh_device_input)
            )
        # What the compiler asks the device about itself, answered for it.
        # Without a GPU these probes say no, assume 128 SMs or fail. An
        # NVIDIA GPU of this capability has tensor descriptors when the
        # installed Triton does, and takes maxnreg, which a config's
        # normalization caps by the device's registers. The probes that a
        # module binds by name are answered where it bound them.
        stack.enter_context(patch.object(runtime, "get_num_sm", num_sm))
        for module, probe, answer in (
            (_compat, "_supports_tensor_descriptor", descriptors),
            (_compat, "_supports_maxnreg", True),
            (_compat, "_regs_per_block", model.registers),
            (config_spec, "_regs_per_block", model.registers),
            (_compat, "num_compute_units", facts.num_sm),
            (config_spec, "num_compute_units", facts.num_sm),
        ):
            stack.enter_context(patch.object(module, probe, return_value=answer))
        yield


def _triton_has_tensor_descriptors() -> bool:
    """The part of ``helion._compat._supports_tensor_descriptor`` that asks
    the installed Triton, not the device."""
    import triton.language as tl

    return hasattr(tl, "make_tensor_descriptor") or hasattr(
        tl, "_experimental_make_tensor_descriptor"
    )


def render_launch(
    tree: Path, launch: Mapping[str, Any], configs: Sequence[object]
) -> tuple[str, str]:
    """The normalized source of one launch and the name of the backend that
    generated it. Call inside ``render_target``."""
    import torch

    inference = launch.get("inference", False)
    with (
        launch_environment(launch.get("env", {})),
        torch.inference_mode(inference),
    ):
        file, name = launch["function"]
        module = import_module_as(tree, file, launch["module"])
        kernel = (
            _rebuild_kernel(module, name, launch["factory"], configs[launch["config"]])
            if "factory" in launch
            else getattr(module, name)
        )
        arguments = build_arguments(launch["args"])
        bound = kernel.bind(arguments)
        # ``bind`` answers with the bound kernel of an earlier launch that
        # has the same binding, and the mode is no part of a binding. A
        # kernel traces otherwise in inference mode, so one that was traced
        # in the other mode (by an earlier launch, or when its module was
        # imported) is bound again, as the device bound this launch's own
        # in its mode.
        if _TRACED_IN_INFERENCE.get(bound, inference) != inference:
            kernel.reset()
            bound = kernel.bind(arguments)
        # Host code reads the values of its tensor arguments while the source
        # is generated (a table of sizes, a layout). A call on the device
        # hands it the call's tensors, and so does this. A bound kernel
        # alone has only weak references to the tensors it was made with,
        # which for the kernel of an earlier launch are that launch's, and
        # gone.
        tensors: dict[str, object] = {
            name: value
            for name, value in zip(
                bound.kernel.signature.parameters, arguments, strict=False
            )
            if isinstance(value, torch.Tensor)
        }
        with bound.env.use_runtime_arg_values(tensors):
            code = bound.to_code(configs[launch["config"]], output_origin_lines=False)
    return normalize_source(code), bound.env.backend.name


def generated_sources(code: str) -> list[str]:
    """``code`` and the sources that it loads as modules of their own
    (``PyCodeCache.load`` of a literal), with those that they load in turn."""
    sources: list[str] = []
    pending = [code]
    while pending:
        source = pending.pop(0)
        sources.append(source)
        tree = ast.parse(source)
        loaders = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "torch._inductor.codecache"
            for alias in node.names
            if alias.name == "PyCodeCache"
        }
        pending.extend(
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in loaders
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        )
    return sources


def imported_values(tree: Path, code: str) -> list[object]:
    """What the ``helion`` imports of generated source bind: the modules, and
    the objects that it imports from them by name."""
    values: list[object] = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            values.extend(
                importlib.import_module(alias.name)
                for alias in node.names
                if alias.name.split(".")[0] == "helion"
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and not node.level
            and node.module is not None
            and node.module.split(".")[0] == "helion"
        ):
            module = importlib.import_module(node.module)
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                values.append(
                    importlib.import_module(submodule)
                    if module_file(tree, submodule)
                    else getattr(module, alias.name)
                )
    return values


def _defining_module(value: object) -> str | None:
    if isinstance(value, types.ModuleType):
        return value.__name__
    module = getattr(value, "__module__", None)
    return module if isinstance(module, str) else None


def _called_functions(function: types.FunctionType) -> Iterator[types.FunctionType]:
    """The functions that ``function`` names as globals of its module."""
    codes = [function.__code__]
    while codes:
        code = codes.pop()
        codes.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
        for name in code.co_names:
            called = function.__globals__.get(name)
            if isinstance(called, types.FunctionType):
                yield called


def _module_name(relative: str) -> str:
    """``runtime/cute/launcher.py`` of the package as ``helion.runtime.cute.launcher``."""
    parts = ["helion", *relative.removesuffix(".py").split("/")]
    return ".".join(parts).removesuffix(".__init__")


def _assigned(code: str, attribute: str) -> Iterator[Any]:
    """The literals that generated source assigns to ``<kernel>.<attribute>``."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Attribute) and target.attr == attribute
            for target in node.targets
        ):
            yield ast.literal_eval(node.value)


@functools.cache
def _registered_kinds(path: Path) -> frozenset[str]:
    """The kinds under which the module at ``path`` registers external device
    kernels (``source_dependencies.set_helper_source_hash``)."""
    return frozenset(
        node.args[1].value
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "set_helper_source_hash"
        and len(node.args) == 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    )


def cute_keyed_modules(
    tree: Path, sources: Sequence[str], values: Sequence[object]
) -> set[str]:
    """The modules whose sources the CuTe runtime keys a compiled kernel on
    besides the generated source (``disk_cache_key`` of
    ``helion.runtime.cute.compile_cache``), found as it finds them:

    - the sources that ``helion.runtime.cute.source_dependencies`` lists for
      every kernel (the launcher and the host wrapper emitters among them,
      which write the ``@cute.jit`` wrapper) and for the kinds of this one:
      those of its wrapper plans and helper kinds, and those under which a
      helper module that it reaches registers an external device kernel;
    - the helper modules that the kernel's globals (``values``, what the
      source imports) and its wrappers' namespaces reach
      (``referenced_helper_sources``);
    - the SASS checker, for a kernel that declares checks.

    The key also holds what the runtime works out for the launch (the
    compile options with its defaults, the shared memory to reserve, how the
    kernel is launched): the module that computes the key counts, the
    modules that it takes those from, and the modules that it imports,
    where it uses them as well: it compiles through the standalone
    launcher, which turns the option string of a launch into the options
    that the DSL compiles under.

    ``sources`` are the generated source and the sources that it loads."""
    from helion.runtime.cute import compile_cache
    from helion.runtime.cute import source_dependencies
    from helion.runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS

    plans = [
        plan
        for source in sources
        for assigned in _assigned(source, "_helion_cute_wrapper_plans")
        for plan in assigned
    ]
    kinds = [plan.get("kind", "") for plan in plans]
    for source in sources:
        for assigned in _assigned(source, "_helion_cute_helper_kinds"):
            kinds.extend(assigned)
    namespace: dict[str, object] = {f"import{n}": v for n, v in enumerate(values)}
    for plan in plans:
        emitter = HOST_WRAPPER_EMITTERS[plan["kind"]]
        if emitter.namespace is not None:
            namespace.update(emitter.namespace(plan))
    reached = source_dependencies.referenced_helper_sources(namespace)
    assert reached is not None, "a helper module of the kernel has no source"
    modules = {_module_name(relative) for relative, _fingerprint in reached}
    for module in sorted(modules):
        file = module_file(tree, module)
        assert file is not None, module
        kinds.extend(sorted(_registered_kinds(file)))
    keyed = source_dependencies.wrapper_source_dependencies(kinds)
    assert keyed is not None, "a source that the runtime keys on is missing"
    modules.update(_module_name(relative) for relative, _fingerprint in keyed)
    if any(
        checks
        for source in sources
        for checks in _assigned(source, "_helion_cute_sass_checks")
    ):
        checker = source_dependencies.sass_check_source_dependencies()
        assert checker is not None, "the SASS checker has no source"
        modules.update(_module_name(relative) for relative, _fingerprint in checker)
    modules.add(compile_cache.__name__)
    modules.update(
        name
        for name in map(_defining_module, vars(compile_cache).values())
        if name is not None
    )
    key_file = module_file(tree, compile_cache.__name__)
    assert key_file is not None, compile_cache.__name__
    modules.update(helion_imports(key_file.read_text(), compile_cache.__package__))
    return {module for module in modules if module_file(tree, module)}


def launch_dependencies(tree: Path, code: str, backend: str) -> list[str]:
    """The ``helion`` modules that decide, with the generated source, what
    the device runs: a launch with the same source in two checkouts is the
    same launch only over the same code in these.

    They are the modules that the source imports, the modules that define
    what it imports from them by name, and the modules of the functions that
    an imported function calls: ``helion.runtime.default_launcher`` hands a
    Triton launch, with the options that Triton compiles it under, to the
    launcher of ``helion.runtime.triton.launcher``. For a CuTe launch they
    are also the modules whose sources the runtime keys the compiled kernel
    on (``cute_keyed_modules``). Call in the process that rendered ``code``,
    with the checkout's ``helion`` imported."""
    sources = generated_sources(code)
    names = {name for source in sources for name in helion_imports(source)}
    values = [value for source in sources for value in imported_values(tree, source)]
    names.update(name for name in map(_defining_module, values) if name is not None)
    for value in values:
        if isinstance(value, types.FunctionType):
            names.update(called.__module__ for called in _called_functions(value))
    if backend == "cute":
        names |= cute_keyed_modules(tree, sources, values)
    return sorted(
        name
        for name in names
        if name.split(".")[0] == "helion" and module_file(tree, name)
    )


def _failure(tree: Path, error: Exception) -> tuple[str, list[str]]:
    """What a failure says and where it ends, to be called while it is being
    handled. Without the checkout's path, which a compiler error quotes: two
    checkouts fail alike when the message is the same."""
    message = f"{type(error).__name__}: {error}".strip()
    lines = traceback.format_exc().splitlines()[-12:]
    return (
        message.replace(str(tree), "<checkout>")[:2000],
        [line.replace(str(tree), "<checkout>") for line in lines],
    )


def render_kernel(
    tree: Path, record: Mapping[str, Any], out: Path
) -> dict[str, object]:
    """Render every launch of one record into ``out``; return its index."""
    out.mkdir(parents=True, exist_ok=True)
    # What an earlier run left in the same directory is not this run's.
    for stale in [*out.glob("[0-9][0-9][0-9][0-9].py"), out / "index.json"]:
        stale.unlink(missing_ok=True)
    name = record["kernel"]
    rows: list[dict[str, object]] = []
    modules: dict[str, str] = {}
    with render_target(record["hardware"]):
        # The benchmark's own first step, as pretuned_kernels/run.py takes
        # it: the launches name modules that this import loads.
        registered = _kernel_directory(tree, name) / f"{name}.py"
        import_module_as(
            tree, registered.relative_to(tree).as_posix(), registered_module(name)
        )
        for number, launch in enumerate(record["launches"]):
            row: dict[str, object] = {
                "id": f"{number:04d}",
                "function": "::".join(launch["function"]),
                "args": ", ".join(summarize(item) for item in launch["args"]),
                "config": launch["config"],
            }
            rows.append(row)
            try:
                code, backend = render_launch(tree, launch, record["configs"])
            except Exception as e:
                row["error"], row["traceback"] = _failure(tree, e)
                continue
            (out / f"{row['id']}.py").write_text(code)
            row["sha256"] = source_digest(code)
            try:
                imports = launch_dependencies(tree, code, backend)
                for module in imports:
                    if module not in modules:
                        file = module_file(tree, module)
                        assert file is not None, module
                        modules[module] = code_digest(file.read_text())
            except Exception as e:
                # The source stands. The code that it is built over is not
                # known (a module was not found, or does not parse), so no
                # comparison can call this launch the same.
                row["unresolved"], row["traceback"] = _failure(tree, e)
                continue
            row["imports"] = imports
    index = {
        "kernel": name,
        "files": file_digests(tree, record["files"]),
        "modules": dict(sorted(modules.items())),
        "launches": rows,
    }
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def cmd_render_kernel(args: argparse.Namespace) -> int:
    tree = Path(args.tree).resolve()
    sys.path.insert(0, str(tree))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        render_kernel(tree, read_launches(Path(args.record)), out)
    except Exception as error:
        # Native modules can print shutdown diagnostics after the traceback.
        # Preserve the exception separately and keep the full log.
        (out / "error.txt").write_text(
            _failure(tree, error)[0], encoding="utf-8", errors="backslashreplace"
        )
        raise
    return 0


def render_tree(
    tree: Path,
    records: Mapping[str, Path],
    out: Path,
    *,
    jobs: int,
    python: str,
    announce: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Render each record against ``tree`` in a process of its own, ``jobs`` at
    a time. A kernel whose process fails has an ``error`` instead of launches."""
    out.mkdir(parents=True, exist_ok=True)

    def one(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
        name, record = item
        target = out / name
        environment = _environment(tree)
        environment["CUDA_VISIBLE_DEVICES"] = ""
        command = [python, __file__, "_render-kernel", str(tree), str(record)]
        command += [str(target)]
        target.mkdir(parents=True, exist_ok=True)
        error_path = target / "error.txt"
        error_path.unlink(missing_ok=True)
        reason = None
        with (target / "render.log").open("w") as log:
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    cwd=tree,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=_RENDER_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                reason = f"no result after {_RENDER_TIMEOUT} seconds"
        index_path = target / "index.json"
        if reason is None and (result.returncode != 0 or not index_path.is_file()):
            if error_path.is_file():
                reason = error_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
            if not reason:
                tail = (
                    (target / "render.log")
                    .read_text(errors="replace")
                    .rstrip()
                    .splitlines()[-1:]
                )
                reason = tail[0] if tail else f"exit status {result.returncode}"
        if reason is not None:
            announce(f"  {tree.name}: {name}: render failed: {reason}")
            return name, {"kernel": name, "error": reason, "launches": []}
        with index_path.open() as f:
            index = json.load(f)
        announce(f"  {tree.name}: {name}: {len(index['launches'])} launches")
        return name, index

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return dict(pool.map(one, records.items()))


def _environment(tree: Path) -> dict[str, str]:
    """The environment of a process that imports ``tree``'s helion, as do the
    interpreters it starts: an installed helion may be another checkout."""
    # A local tuning shell can bypass the nightly's saved configs, e.g.
    # HELION_AUTOTUNE_EFFORT=none or HELION_AOT_MODE=collect. Each worker
    # starts with the nightly defaults and replays only benchmark overrides.
    baselines = {"HELION_CUTLASS_GROUPED_GEMM_SOURCE", "HELION_DEEPGEMM_ROOT"}
    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("HELION_") or k in baselines
    }
    environment["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(tree), environment.get("PYTHONPATH")) if p
    )
    return environment


def _select(records: dict[str, Path], kernels: str | None) -> dict[str, Path]:
    if not kernels:
        return records
    names = [name.strip() for name in kernels.split(",") if name.strip()]
    missing = [name for name in names if name not in records]
    if missing:
        raise SystemExit(f"no launch record for: {', '.join(missing)}")
    return {name: records[name] for name in names}


def _default_jobs() -> int:
    return max(1, min(8, (os.cpu_count() or 4) // 4))


def cmd_render(args: argparse.Namespace) -> int:
    records = _select(recorded_kernels(REPO_ROOT, args.hardware), args.kernels)
    indexes = render_tree(
        REPO_ROOT,
        records,
        # Absolute: the render processes run in the checkout's root.
        Path(args.out).resolve(),
        jobs=args.jobs,
        python=sys.executable,
        announce=print,
    )
    failed = [
        name
        for name, index in indexes.items()
        if "error" in index
        or any("error" in row or "unresolved" in row for row in index["launches"])
    ]
    for name in failed:
        print(
            f"{name}: some launches did not render, or what they are built "
            f"over was not found; see {args.out}/{name}"
        )
    return 2 if failed else 0


# ---------------------------------------------------------------------------
# compare: two checkouts
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class KernelComparison:
    name: str
    # The launches on record: each is in exactly one of the groups below,
    # unless a checkout gave no result for the kernel (``unrendered``).
    launches: int = 0
    same: int = 0
    different: list[str] = dataclasses.field(default_factory=list)
    helper: list[str] = dataclasses.field(default_factory=list)
    fail_alike: list[str] = dataclasses.field(default_factory=list)
    fail_unlike: list[str] = dataclasses.field(default_factory=list)
    fail_base: list[str] = dataclasses.field(default_factory=list)
    fail_head: list[str] = dataclasses.field(default_factory=list)
    # The same source in both, over code that a checkout could not name.
    unresolved: list[str] = dataclasses.field(default_factory=list)
    unrendered: list[str] = dataclasses.field(default_factory=list)
    # The base has no such kernel: there is nothing to compare its launches
    # with. ``same`` counts those that render here over code that was found.
    # Of those that do not render, ``fail_recorded`` holds the ones that the
    # record says do not render on CPU, and ``fail_head`` the others.
    new: bool = False
    fail_recorded: list[str] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)

    @property
    def changed(self) -> bool:
        """Whether the two checkouts disagree on a launch of this kernel."""
        return not self.new and bool(
            self.different
            or self.helper
            or self.fail_unlike
            or self.fail_base
            or self.fail_head
        )

    @property
    def broken(self) -> bool:
        """Whether a launch of this new kernel does not render, and its
        record does not say so."""
        return self.new and bool(self.fail_head)

    @property
    def incomplete(self) -> bool:
        """Whether the comparison could not be made for some of its launches."""
        return bool(self.unrendered or self.unresolved or self.broken)


def compare_kernel(
    name: str,
    launches: int,
    base: Mapping[str, Any] | None,
    head: Mapping[str, Any],
    failing: Collection[str] = (),
) -> KernelComparison:
    """Classify the ``launches`` launches on record of one kernel from the
    render indexes of the two checkouts; ``base`` is ``None`` for a kernel
    that the base does not have. ``failing`` are the launches that the
    record says do not render on CPU (``cpu_renders``)."""
    result = KernelComparison(name, launches, new=base is None)
    sides = (("base", base), ("this checkout", head))
    for side, index in sides:
        if index is not None and "error" in index:
            result.unrendered.append(side)
            result.notes.append(f"{side} did not render: {index['error']}")
    if result.unrendered:
        return result
    if base is None:
        # Nothing to compare with. Its launches still have to render: the
        # next comparison has this checkout for its base. One that is on
        # record as not rendering on CPU may fail, as it would in both
        # checkouts of that comparison.
        rows = {row["id"]: row for row in head["launches"]}
        for number in range(launches):
            key = f"{number:04d}"
            if "sha256" not in rows.get(key, {}):
                known = key in failing
                (result.fail_recorded if known else result.fail_head).append(key)
            elif "unresolved" in rows[key]:
                result.unresolved.append(key)
            else:
                result.same += 1
        # A launch over code that was not found has rendered too.
        rendered = result.same + len(result.unresolved)
        result.notes.append(
            "new in this checkout, the base has no such kernel: "
            f"{rendered} of {launches} launches render"
        )
        return result
    base_modules, head_modules = base["modules"], head["modules"]
    # A module that only one checkout has differs too.
    modules_differ = {
        module
        for module in {*base_modules, *head_modules}
        if base_modules.get(module) != head_modules.get(module)
    }
    missing = {"error": "not rendered"}
    base_rows = {row["id"]: row for row in base["launches"]}
    head_rows = {row["id"]: row for row in head["launches"]}
    changed_modules: set[str] = set()
    for number in range(launches):
        key = f"{number:04d}"
        old, new = base_rows.get(key, missing), head_rows.get(key, missing)
        if "error" in new and "error" in old:
            alike = new["error"] == old["error"]
            (result.fail_alike if alike else result.fail_unlike).append(key)
        elif "error" in new:
            result.fail_head.append(key)
        elif "error" in old:
            result.fail_base.append(key)
        elif new["sha256"] != old["sha256"]:
            result.different.append(key)
        elif "unresolved" in new or "unresolved" in old:
            result.unresolved.append(key)
        elif modules := {*new["imports"], *old["imports"]} & modules_differ:
            result.helper.append(key)
            changed_modules |= modules
        else:
            result.same += 1
    if base["files"] != head["files"]:
        result.notes.append("the benchmark's own files differ between the checkouts")
    if changed_modules:
        result.notes.append(
            "same source over modules that differ: "
            + ", ".join(sorted(changed_modules))
        )
    return result


def _diff_signature(diff: Sequence[str]) -> str:
    """Launches with the same changed lines share a signature."""
    changed = [
        line
        for line in diff
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    return _sha256("\n".join(changed).encode())[:12]


def write_diffs(
    comparison: KernelComparison, base_out: Path, head_out: Path, out: Path
) -> dict[str, list[str]]:
    """Write a unified diff for each launch whose source differs; return the
    launches of each diff signature."""
    groups: dict[str, list[str]] = {}
    # What an earlier run left in the same directory is not this run's.
    for stale in (out / comparison.name).glob("[0-9][0-9][0-9][0-9].diff"):
        stale.unlink()
    for key in comparison.different:
        paths = [d / comparison.name / f"{key}.py" for d in (base_out, head_out)]
        texts = [path.read_text().splitlines() for path in paths]
        diff = list(
            difflib.unified_diff(*texts, "base", "this checkout", lineterm="", n=2)
        )
        target = out / comparison.name / f"{key}.diff"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(diff) + "\n")
        groups.setdefault(_diff_signature(diff), []).append(key)
    return groups


def _no_source(comparisons: Sequence[KernelComparison]) -> bool:
    """Matching errors alone cannot establish that any code stayed the same."""
    return all(
        item.launches == len(item.fail_alike) + len(item.fail_recorded)
        for item in comparisons
    )


def report(
    comparisons: Sequence[KernelComparison],
    groups: Mapping[str, Mapping[str, Sequence[str]]],
    notices: Sequence[str],
    out: Path,
    hardware: str = "b200",
) -> str:
    """The table and the verdict that ``compare`` prints for the launch
    records of ``hardware``."""
    header = f"{'kernel':34s} {'launches':>8s} {'same':>6s} {'differ':>6s} "
    lines = [header + f"{'modules':>7s} {'fail':>5s}"]
    for item in comparisons:
        failed = [item.fail_alike, item.fail_unlike, item.fail_base, item.fail_head]
        failed.append(item.fail_recorded)
        same = "new" if item.new else str(item.same)
        lines.append(
            f"{item.name:34s} {item.launches:8d} {same:>6s} "
            f"{len(item.different):6d} {len(item.helper):7d} "
            f"{sum(map(len, failed)):5d}"
        )
        lines.extend(f"    {note}" for note in item.notes)
        for label, keys in (
            ("fail in both checkouts alike", item.fail_alike),
            ("fail in both checkouts, each in its own way", item.fail_unlike),
            ("render in this checkout only", item.fail_base),
            ("do not render" if item.new else "render in base only", item.fail_head),
            ("do not render on CPU, as their record says", item.fail_recorded),
            ("same source, over code that could not be found", item.unresolved),
        ):
            if keys:
                lines.append(f"    {label}: {len(keys)} ({_abbreviate(keys)})")
        for signature, keys in groups.get(item.name, {}).items():
            example = out / "diffs" / item.name / f"{keys[0]}.diff"
            lines.append(
                f"    differ, change {signature}: {len(keys)} launches "
                f"({_abbreviate(keys)}), e.g. {example}"
            )
    # A kernel that is new here has no launch to be the same or to differ.
    compared = [item for item in comparisons if not item.new]
    total = sum(item.launches for item in compared)
    same = sum(item.same for item in compared)
    changed = [item.name for item in comparisons if item.changed]
    unrendered = [item.name for item in comparisons if item.unrendered]
    unresolved = [item.name for item in comparisons if item.unresolved]
    broken = [item.name for item in comparisons if item.broken]
    new = [item.name for item in comparisons if item.new]
    counted = f"{same} of {total} launches are the same in both checkouts"
    differ = f"{len(changed)} of {len(compared)} kernels differ: {', '.join(changed)}"
    lines.append("")
    lines.extend(notices)
    if unrendered or unresolved or broken:
        reasons = []
        if unrendered:
            reasons.append(
                f"{len(unrendered)} of {len(comparisons)} kernels were not "
                f"rendered: {', '.join(unrendered)}"
            )
        if unresolved:
            reasons.append(
                "the code behind the source of some launches could not be "
                f"found: {', '.join(unresolved)}"
            )
        if broken:
            reasons.append(
                "launches of a kernel that is new in this checkout do not "
                f"render: {', '.join(broken)}"
            )
        if changed:
            reasons.append(differ)
        verdict = f"INCOMPLETE: {counted}; " + "; ".join(reasons)
        stuck = {*unrendered, *unresolved, *broken}
        names = ", ".join(item.name for item in comparisons if item.name in stuck)
        retry = (
            "NEXT: this is no pass. Fix what keeps these kernels from being "
            f"compared, and compare again: {names}."
        )
        if changed:
            retry += (
                f" The kernels that differ already ({', '.join(changed)}) "
                "stay to be covered; the complete comparison says how."
            )
        lines.append(retry)
    elif _no_source(comparisons):
        lines.append(
            "NEXT: inspect the render failures and check these kernels on "
            f"{MODELLED_HARDWARE[hardware].facts}."
        )
        verdict = "INCOMPLETE: no launch rendered on CPU"
    elif changed:
        verdict = f"DIFFERENT: {counted}; {differ}"
        lines.extend(next_steps(changed, hardware))
    else:
        alike = sum(len(item.fail_alike) for item in comparisons)
        suffix = f" ({alike} fail to render in both alike)" if alike else ""
        verdict = (
            f"IDENTICAL: {same} of {total} launches of {len(compared)} "
            f"kernels are the same in both checkouts{suffix}"
        )
    if new:
        verdict += f"; new in this checkout: {', '.join(new)}"
    if notices:
        verdict += " (limited coverage, see notes above)"
    lines.append(verdict)
    return "\n".join(lines)


def next_steps(changed: Sequence[str], hardware: str = "b200") -> list[str]:
    """Suggest a paired measurement on the hardware that produced the record."""
    gpu = MODELLED_HARDWARE[hardware].facts
    return [
        (
            "NEXT: inspect the source, dependency or render differences above. "
            "A change alone does not establish a slowdown."
        ),
        (
            f"  Alternate both checkouts on the same idle {gpu}. Save a separate "
            "output for each run."
        ),
        (
            "    env -u HELION_BACKEND python pretuned_kernels/run.py "
            f"--kernels {','.join(changed)} --output artifacts/pretuned-$(date +%s).json"
        ),
        f"  If no {gpu} is available, list the unmeasured kernels in the PR.",
    ]


def _abbreviate(keys: Sequence[str]) -> str:
    return ", ".join(keys[:4]) + (", ..." if len(keys) > 4 else "")


def coverage_notices(
    tree: Path, hardware: str, records: Mapping[str, Path], *, unrecorded: bool
) -> list[str]:
    """What the comparison of ``records`` does not cover: records that are
    out of date or partial, launches that the CPU model renders unlike the
    device and, with ``unrecorded``, the registered kernels that are not
    compared at all: those with no record, and those that are pretuned only
    for hardware without a CPU model."""
    notices = []
    stale = []
    for name, path in records.items():
        record = read_launches(path)
        launches = record["launches"]
        if out_of_date(tree, record):
            stale.append(name)
        # A launch that was never checked against the device counts as unlike.
        unlike = [
            launch for launch in launches if not launch.get("cpu_matches_device", False)
        ]
        if unlike:
            # Without a CPU render; never compared with the device (no check,
            # or no source of the device to compare with); or another source.
            failing = unchecked = 0
            for launch in unlike:
                if launch.get("cpu_renders") is False:
                    failing += 1
                elif "cpu_matches_device" not in launch or (
                    "device_source" not in launch
                ):
                    unchecked += 1
            groups = (
                (failing, "without a CPU render"),
                (unchecked, "not checked against the device"),
                (
                    len(unlike) - failing - unchecked,
                    "with another source than the device compiled",
                ),
            )
            notices.append(
                f"NOTE: {name}: {len(unlike)} of its {len(launches)} launches "
                "are not known to render on CPU what the device compiled ("
                + ", ".join(f"{count} {what}" for count, what in groups if count)
                + "); for those the comparison sees less"
            )
        if "incomplete" in record or record["skipped"]:
            relative = path.relative_to(
                tree if path.is_relative_to(tree) else REPO_ROOT
            )
            notices.append(
                f"NOTE: {name}: the record does not hold every launch of the "
                f"benchmark; see {relative}"
            )
    if stale:
        notices.append(
            "NOTE: files changed after the launches were recorded; record "
            f"again on a {hardware}: {', '.join(stale)}"
        )
    if unrecorded:
        missing, other, unmodelled = [], [], []
        for name in _registered(tree):
            directory = _kernel_directory(tree, name)
            if name in records:
                continue
            if heuristic_files(directory, name, hardware):
                missing.append(name)
            elif any(
                heuristic_files(directory, name, modelled)
                for modelled in MODELLED_HARDWARE
                if modelled != hardware
            ):
                other.append(name)
            else:
                unmodelled.append(name)
        if missing:
            notices.append(
                f"NOTE: no {hardware} launch record, so not compared: "
                + ", ".join(missing)
            )
        if other:
            notices.append(
                f"NOTE: pretuned for a different target, outside this {hardware} "
                "comparison: " + ", ".join(other)
            )
        if unmodelled:
            notices.append(
                "NOTE: pretuned only for hardware without a CPU model, so not "
                "compared: " + ", ".join(unmodelled)
            )
    return notices


@contextlib.contextmanager
def base_checkout(
    args: argparse.Namespace, scratch: Path, repository: Path
) -> Iterator[Path]:
    """The base checkout: ``--base-tree``, or a temporary worktree of
    ``--base`` in ``repository``, where the compared checkout found it."""
    if args.base_tree:
        yield Path(args.base_tree).resolve()
        return
    tree = scratch / "base"
    git = ["git", "-C", str(repository)]
    added = subprocess.run(
        [*git, "worktree", "add", "--detach", str(tree), args.base],
        check=False,
        stdout=subprocess.DEVNULL,
    )
    if added.returncode != 0:
        raise SystemExit(
            f"cannot check out the base {args.base!r} (git says why above)"
        )
    try:
        yield tree
    finally:
        subprocess.run(
            [*git, "worktree", "remove", "--force", str(tree)],
            check=False,
            stdout=subprocess.DEVNULL,
        )


def _describe_checkout(tree: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(tree), "log", "-1", "--format=%h %s"],
        check=False,
        capture_output=True,
        text=True,
    )
    return f"{tree} ({result.stdout.strip()[:72]})" if result.stdout else str(tree)


def _merge_base(tree: Path) -> str:
    """The commit of ``origin/main`` that ``tree`` is based on: the base
    without the stack, whatever landed since the stack was last rebased."""
    result = subprocess.run(
        ["git", "-C", str(tree), "merge-base", "origin/main", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            "cannot find the commit of origin/main that this checkout is based "
            "on; name the base with --base or --base-tree"
        )
    return result.stdout.strip()


def cmd_compare(args: argparse.Namespace) -> int:
    head_tree = Path(args.tree).resolve() if args.tree else REPO_ROOT
    available = recorded_kernels(REPO_ROOT, args.hardware)
    try:
        records = _select(available, args.kernels)
    except SystemExit as error:
        print(f"INCOMPLETE: {error}")
        return 2
    if not records:
        for note in coverage_notices(head_tree, args.hardware, {}, unrecorded=True):
            print(note)
        print(f"INCOMPLETE: no {args.hardware} launch records under {PRETUNED_DIR}/")
        return 2
    if not args.base_tree and not args.base:
        args.base = _merge_base(head_tree)
    out = Path(args.out or tempfile.mkdtemp(prefix="pretuned-codegen-")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="pretuned-codegen-base-") as scratch,
        base_checkout(args, Path(scratch), head_tree) as base_tree,
    ):
        print(f"base:          {_describe_checkout(base_tree)}")
        print(f"this checkout: {_describe_checkout(head_tree)}")
        print(f"sources, diffs and logs: {out}")
        print(f"rendering {len(records)} kernels in both ({args.jobs} at a time)")
        # A kernel that the base does not register is new in this checkout:
        # the base has nothing to render for it.
        known = set(_registered(base_tree))
        shared = {name: path for name, path in records.items() if name in known}
        common = {"jobs": args.jobs, "python": sys.executable, "announce": print}
        with ThreadPoolExecutor(max_workers=2) as pool:
            base_job = pool.submit(
                render_tree, base_tree, shared, out / "base", **common
            )
            head_job = pool.submit(
                render_tree, head_tree, records, out / "head", **common
            )
            base, head = base_job.result(), head_job.result()
    comparisons = []
    for name, record in records.items():
        launches = read_launches(record)["launches"]
        # Only what a record says excuses a failure: a launch that was never
        # checked against the device has to render.
        failing = {
            f"{number:04d}"
            for number, launch in enumerate(launches)
            if launch.get("cpu_renders") is False
        }
        comparisons.append(
            compare_kernel(name, len(launches), base.get(name), head[name], failing)
        )
    groups = {
        item.name: write_diffs(item, out / "base", out / "head", out / "diffs")
        for item in comparisons
    }
    notices = coverage_notices(
        head_tree, args.hardware, records, unrecorded=not args.kernels
    )
    text = report(comparisons, groups, notices, out, args.hardware)
    (out / "report.txt").write_text(text + "\n")
    print()
    print(text)
    if _no_source(comparisons) or any(item.incomplete for item in comparisons):
        return 2
    return 1 if any(item.changed for item in comparisons) else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0],
        epilog="See the module docstring for what a launch record is.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def kernels_option(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--kernels", help="comma-separated kernel names (default: all on record)"
        )

    def render_options(command: argparse.ArgumentParser) -> None:
        kernels_option(command)
        command.add_argument(
            "--hardware",
            default="b200",
            choices=sorted(MODELLED_HARDWARE),
            help="whose launch records to render (default: b200)",
        )
        command.add_argument(
            "--jobs",
            type=int,
            default=_default_jobs(),
            help="kernels rendered at a time, per checkout (default: %(default)s)",
        )

    compare = commands.add_parser(
        "compare", help="render both checkouts and report what differs"
    )
    render_options(compare)
    compare.add_argument(
        "--base",
        help="the revision to compare against (default: the commit of "
        "origin/main that the compared checkout is based on)",
    )
    compare.add_argument(
        "--base-tree", help="an existing checkout to use as the base instead"
    )
    compare.add_argument(
        "--tree",
        help="another checkout to compare with the base instead of this one "
        "(the launch records stay this checkout's)",
    )
    compare.add_argument("--out", help="where to keep sources, diffs and logs")
    compare.set_defaults(run=cmd_compare)

    render = commands.add_parser("render", help="render this checkout alone")
    render_options(render)
    render.add_argument("--out", required=True)
    render.set_defaults(run=cmd_render)

    record = commands.add_parser(
        "record", help="record the launches of benchmarks, on their hardware"
    )
    kernels_option(record)
    record.set_defaults(run=cmd_record)

    confirm = commands.add_parser(
        "confirm",
        help="note again which launches the CPU model renders as the device "
        "did, in the checkout and the environment the records were taken in",
    )
    render_options(confirm)
    confirm.set_defaults(run=cmd_confirm)

    # One kernel in a process of its own; started by the commands above.
    record_kernel_command = commands.add_parser("_record-kernel")
    record_kernel_command.add_argument("name")
    record_kernel_command.add_argument("hardware")
    record_kernel_command.set_defaults(run=cmd_record_kernel)
    render_kernel_command = commands.add_parser("_render-kernel")
    render_kernel_command.add_argument("tree")
    render_kernel_command.add_argument("record")
    render_kernel_command.add_argument("out")
    render_kernel_command.set_defaults(run=cmd_render_kernel)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
