"""Tests of scripts/pretuned_codegen.py: launch records, CPU renders and the
comparison of two checkouts."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch
import weakref

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.cute import mma_support
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import aot_cache
from helion.autotuner import config_spec
import helion.language as hl
from helion.runtime.cute import compile_cache
from helion.runtime.cute import source_dependencies
from helion.runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS
from helion.runtime.kernel import BoundKernel
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Iterator
    import types

pytestmark = [
    pytest.mark.cpu_only,
    # The script compares what the Triton and CuTe backends generate, and it
    # renders kernels, which ref mode does not compile.
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("renders kernels, which ref mode does not compile"),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "pretuned_codegen.py"


def _load() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("pretuned_codegen", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pretuned_codegen"] = module
    spec.loader.exec_module(module)
    return module


pretuned_codegen = _load()


@helion.kernel()
def _scaled_add(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile] * scale
    return out


_FIXED_CONFIG = {"block_sizes": [64]}


@helion.kernel(config=helion.Config(**_FIXED_CONFIG))
def _fixed_add(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile] * scale
    return out


def _arguments() -> dict[str, object]:
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    return {
        "contiguous": torch.zeros(3, 5, dtype=torch.bfloat16),
        "transposed": base.t(),
        "offset": base[1:, 2:],
        "expanded": torch.zeros(1, 6).expand(4, 6),
        "empty": torch.zeros(0, 4, dtype=torch.int32),
        "worklist": torch.tensor([[0, 0, 193], [1, 224, 257]], dtype=torch.int32),
        "flag": torch.tensor(True),
        "scalars": (1, 2.5, True, None, "mean"),
        "infinite": float("-inf"),
        "nested": [(torch.zeros(2), 3), {"eps": 1e-5, "dtype": torch.float16}],
    }


def test_described_arguments_are_built_with_the_same_description() -> None:
    args = tuple(_arguments().values())
    items = pretuned_codegen.describe_arguments(args)
    # A record is JSON: what is built comes from the text.
    rebuilt = pretuned_codegen.build_arguments(json.loads(json.dumps(items)))
    assert pretuned_codegen.describe_arguments(rebuilt) == items
    for value, built in zip(args, rebuilt, strict=True):
        if isinstance(value, torch.Tensor):
            assert isinstance(built, torch.Tensor)
            assert built.shape == value.shape and built.dtype == value.dtype
            assert built.stride() == value.stride()
            assert built.storage_offset() == value.storage_offset()
            assert built.device.type == "cpu"


def test_a_record_keeps_which_arguments_are_one_tensor_or_share_a_storage() -> None:
    describe = pretuned_codegen.describe_arguments
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    plain = {"shape": [4, 6], "dtype": "float32"}
    # A binding is keyed on both, so these are three launches, not one.
    assert describe((x, x.clone())) == [plain, plain]
    assert describe((x, x)) == [{**plain, "same": 0}, {**plain, "same": 0}]
    shared = {**plain, "storage": 0}
    assert describe((x, x.view(4, 6))) == [shared, shared]
    # Through containers, and through a view of another dtype.
    items = describe((x, [x[1:], (x.view(torch.int32)[0], 3)], {"again": x}))
    assert items[0] == {**shared, "same": 0} == items[2]["dict"]["again"]
    built = pretuned_codegen.build_arguments(json.loads(json.dumps(items)))
    assert describe(built) == items
    assert built[0] is built[2]["again"]
    rows, (as_int, three) = built[1]
    assert three == 3 and as_int.dtype == torch.int32 and as_int.shape == (6,)
    built[0][1, 0] = 5.0
    assert rows[0, 0] == 5.0  # the views share the memory again
    # Tensors of two storages, each shared: numbered as they first appear.
    y = torch.zeros(8)
    numbers = [item.get("storage") for item in describe((y[:4], x, y[4:], x.t()))]
    assert numbers == [0, 1, 0, 1]


def test_layouts_that_contiguity_does_not_tell_are_kept() -> None:
    describe = pretuned_codegen.describe_arguments
    build = pretuned_codegen.build_arguments
    # The stride of a dimension of size one, which is_contiguous() ignores.
    (item,) = describe((torch.empty_strided((1, 4), (99, 1)),))
    assert item["stride"] == [99, 1]
    assert build([item])[0].stride() == (99, 1)
    # An expanded tensor's values land although its elements share memory.
    (item,) = describe((torch.tensor([[1, 2, 3]]).expand(2, 3),))
    (counts,) = build([item])
    assert counts.tolist() == [[1, 2, 3], [1, 2, 3]] and counts.stride() == (0, 1)
    # Its storage is what it reaches, not its expanded size.
    (wide,) = build(describe((torch.zeros(1, 1).expand(1 << 20, 1 << 12),)))
    assert wide.shape == (1 << 20, 1 << 12)
    assert wide.untyped_storage().nbytes() == 4


def test_small_integer_tensors_keep_their_values_and_others_do_not() -> None:
    describe = pretuned_codegen.describe_arguments
    build = pretuned_codegen.build_arguments
    worklist = _arguments()["worklist"]
    assert isinstance(worklist, torch.Tensor)
    (item,) = describe((worklist,))
    assert item["values"] == [[0, 0, 193], [1, 224, 257]]
    assert torch.equal(build([item])[0], worklist)
    assert "values" not in describe((torch.ones(2, 2),))[0]
    assert "values" not in describe((torch.ones(65, dtype=torch.int8),))[0]
    # A view with values gets them at the view's elements.
    view = torch.arange(12, dtype=torch.int64).reshape(3, 4)[1:, ::2]
    assert torch.equal(build(describe((view,)))[0], view)


def test_a_longer_table_keeps_its_values_as_runs_when_they_are_few() -> None:
    describe = pretuned_codegen.describe_arguments
    build = pretuned_codegen.build_arguments
    # A table that names a group for each row, with padding rows between.
    layout = torch.cat(
        [torch.full((100,), 0), torch.full((28,), -1), torch.full((512,), 1)]
    ).to(torch.int32)
    (item,) = describe((layout,))
    assert item == {
        "shape": [640],
        "dtype": "int32",
        "runs": [[0, 100], [-1, 28], [1, 512]],
    }
    assert torch.equal(build(json.loads(json.dumps([item])))[0], layout)
    # Runs are in row-major order, whatever the layout of the tensor.
    mask = torch.zeros(3, 400, dtype=torch.bool)[:, ::2]
    mask[1] = True
    (item,) = describe((mask,))
    assert item["runs"] == [[False, 200], [True, 200], [False, 200]]
    (built,) = build([item])
    assert torch.equal(built, mask) and built.stride() == mask.stride()
    # Many runs, a float table and a table beyond the limit keep no values.
    assert "runs" not in describe((torch.arange(65),))[0]
    assert "runs" not in describe((torch.zeros(65),))[0]
    limit = pretuned_codegen._RUN_ELEMENTS
    assert "runs" in describe((torch.zeros(1, dtype=torch.int8).expand(limit),))[0]
    assert (
        "runs" not in describe((torch.zeros(1, dtype=torch.int8).expand(limit + 1),))[0]
    )


@pytest.mark.parametrize(
    "value", [object(), torch.zeros(2, 2).to_sparse(), {1: 2}, SimpleNamespace(a=1)]
)
def test_an_argument_that_cannot_be_rebuilt_is_refused(value: object) -> None:
    with pytest.raises(pretuned_codegen.Unsupported):
        pretuned_codegen.describe_arguments((value,))


def test_summaries_name_shapes_and_dtypes() -> None:
    described = pretuned_codegen.describe_arguments(tuple(_arguments().values()))
    text = ", ".join(pretuned_codegen.summarize(item) for item in described)
    assert text.startswith("3x5:bfloat16, 6x4:float32, 3x4:float32")
    assert "scalar:bool" in text and "(1, 2.5, True, None, 'mean')" in text


def test_a_record_is_written_one_launch_a_line(tmp_path: Path) -> None:
    record = {
        "kernel": "k",
        "hardware": "b200",
        "files": {"k.py": "0" * 64},
        "configs": [{"block_sizes": [4]}, {"block_sizes": [8]}],
        "launches": [
            {"function": ["a.py", "k"], "backend": "triton", "args": [1], "config": 0},
            {"function": ["a.py", "k"], "backend": "triton", "args": [2], "config": 1},
        ],
        "skipped": [],
    }
    path = pretuned_codegen.launches_path(tmp_path, "k", "b200")
    assert path.name == "k.launches.b200.json"
    pretuned_codegen.write_launches(path, record)
    assert pretuned_codegen.read_launches(path) == record
    lines = path.read_text().splitlines()
    assert sum('"function"' in line for line in lines) == 2
    assert sum(line.lstrip().startswith('{"block_sizes"') for line in lines) == 2
    assert '  "skipped": []' in lines


def test_the_registry_read_from_its_source_is_the_runner_s(tmp_path: Path) -> None:
    runner = pretuned_codegen._load_runner(REPO_ROOT)
    assert pretuned_codegen._registered(REPO_ROOT) == runner.KERNELS
    for name in runner.KERNELS:
        directory = pretuned_codegen._kernel_directory(REPO_ROOT, name)
        assert directory == runner._kernel_directory(name), name
        assert (directory / f"{name}.py").is_file(), name
    # However the list is written: a kernel that is not read is called new.
    registry = tmp_path / "pretuned_kernels" / "run.py"
    registry.parent.mkdir()
    for source in (
        'KERNELS = ["a", "b"]\n',
        'OTHER = ["c"]\nKERNELS: list[str] = [\n    "a",  # first\n    "b"\n]\n',
    ):
        registry.write_text(source)
        assert pretuned_codegen._registered(tmp_path) == ["a", "b"]
    registry.write_text('NAMES = ["a"]\n')
    with pytest.raises(AssertionError, match="no KERNELS list"):
        pretuned_codegen._registered(tmp_path)


def test_the_records_in_the_repository_fit_the_kernels_they_name() -> None:
    """A checked-in record lies beside the module of a registered kernel and
    names files and configs that exist. Whether a record is still current is
    not checked here: recording needs the kernel's hardware, and ``compare``
    says which records are out of date."""
    registered = set(pretuned_codegen._registered(REPO_ROOT))
    paths = sorted((REPO_ROOT / "pretuned_kernels").rglob("*.launches.*.json"))
    assert paths
    for path in paths:
        record = pretuned_codegen.read_launches(path)
        name, hardware = record["kernel"], record["hardware"]
        assert name in registered, path
        directory = pretuned_codegen._kernel_directory(REPO_ROOT, name)
        assert path == pretuned_codegen.launches_path(directory, name, hardware)
        assert record["launches"], path
        assert set(record["files"]) >= {
            Path(launch["function"][0]).as_posix() for launch in record["launches"]
        }, path
        for launch in record["launches"]:
            assert (REPO_ROOT / launch["function"][0]).is_file(), path
            assert 0 <= launch["config"] < len(record["configs"]), path
            assert all(pretuned_codegen.summarize(item) for item in launch["args"])
            if hardware in pretuned_codegen.MODELLED_HARDWARE:
                assert isinstance(launch["cpu_matches_device"], bool), path
                # Only a launch without a CPU render says so, and such a
                # launch is not what the device compiled.
                if "cpu_renders" in launch:
                    assert launch["cpu_renders"] is False, path
                    assert launch["cpu_matches_device"] is False, path


def test_the_files_of_a_record_are_what_its_benchmark_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = tmp_path / "pretuned_kernels" / "k"
    borrowed = tmp_path / "pretuned_kernels" / "other"
    for directory, names in (
        (
            kernel,
            (
                "_helion_aot_k_cuda_sm100.py",
                "_helion_aot_k_cuda_sm90.py",
                "_helion_aot_k_rocm_gfx950.py",
                "_helion_aot_k_bf16_cuda_sm100.py",
                "k.py",
                "k_bf16.py",
            ),
        ),
        (borrowed, ("_helion_aot_part_cuda_sm90.py", "part.py")),
        (tmp_path / "pretuned_kernels", ("_bench.py", "run.py", "unused.py")),
        (tmp_path / "pretuned_kernels", ("scratch.py",)),
        (tmp_path / "helion", ("compiler.py",)),
        (tmp_path / ".venv" / "lib", ("package.py",)),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            (directory / name).write_text(f"# {name}\n")
    (tmp_path / ".gitignore").write_text("scratch.py\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    # The interpreter runs from an environment inside the checkout, which
    # nothing ignores.
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    names = pretuned_codegen.heuristic_files
    # The file of the record's hardware; of unmodelled hardware, all of the
    # kernel's own. Never those of a sibling whose name starts with this one.
    assert [p.name for p in names(kernel, "k", "b200")] == [
        "_helion_aot_k_cuda_sm100.py"
    ]
    assert [p.name for p in names(kernel, "k", "h100")] == [
        "_helion_aot_k_cuda_sm100.py",
        "_helion_aot_k_cuda_sm90.py",
        "_helion_aot_k_rocm_gfx950.py",
    ]
    # The files that the runtime may select on a B200: it falls back from the
    # device's compute capability to older ones of its kind.
    candidates = pretuned_codegen.heuristic_candidates
    assert [p.name for p in candidates(kernel / "k.py", "b200")] == [
        "_helion_aot_k_cuda_sm100.py",
        "_helion_aot_k_cuda_sm90.py",
    ]
    launches = [
        {"function": ["pretuned_kernels/k/k.py", "k"]},
        {"function": ["pretuned_kernels/other/part.py", "part"]},
        {"function": ["pretuned_kernels/other/gone.py", "part"]},
    ]
    imported = {
        "_files_test_sweep": tmp_path / "pretuned_kernels" / "_bench.py",
        "_files_test_runner": tmp_path / "pretuned_kernels" / "run.py",
        "_files_test_compiler": tmp_path / "helion" / "compiler.py",
        "_files_test_package": tmp_path / ".venv" / "lib" / "package.py",
        "_files_test_scratch": tmp_path / "pretuned_kernels" / "scratch.py",
    }
    modules = {name: SimpleNamespace(__file__=str(p)) for name, p in imported.items()}
    modules["_files_test_builtin"] = SimpleNamespace()
    with patch.dict(sys.modules, modules):
        files = pretuned_codegen.benchmark_files(tmp_path, "k", launches, "b200")
    # The project's modules that the benchmark imported, without the compiler,
    # the registry, a file that git ignores and the packages of an
    # environment inside the checkout; the kernels it launched, with the
    # heuristic files that may serve each.
    assert files == [
        "pretuned_kernels/_bench.py",
        "pretuned_kernels/k/_helion_aot_k_cuda_sm100.py",
        "pretuned_kernels/k/_helion_aot_k_cuda_sm90.py",
        "pretuned_kernels/k/k.py",
        "pretuned_kernels/other/_helion_aot_part_cuda_sm90.py",
        "pretuned_kernels/other/part.py",
    ]
    digests = pretuned_codegen.file_digests(tmp_path, files)
    assert sorted(digests) == files
    record = {"kernel": "k", "hardware": "b200", "files": digests}
    record["launches"] = launches[:2]
    assert not pretuned_codegen.out_of_date(tmp_path, record)
    # A heuristic file that the runtime would now select before the one that
    # served the borrowed kernel; then an edit, and a file that is gone.
    preferred = borrowed / "_helion_aot_part_cuda_sm100.py"
    preferred.write_text("# new\n")
    assert pretuned_codegen.out_of_date(tmp_path, record)
    preferred.unlink()
    assert not pretuned_codegen.out_of_date(tmp_path, record)
    (borrowed / "part.py").write_text("# edited\n")
    assert pretuned_codegen.out_of_date(tmp_path, record)
    (tmp_path / "pretuned_kernels" / "_bench.py").unlink()
    edited = pretuned_codegen.file_digests(tmp_path, files)
    assert "pretuned_kernels/_bench.py" not in edited
    assert [name for name in edited if edited[name] != digests[name]] == [
        "pretuned_kernels/other/part.py"
    ]


def test_the_packages_of_an_environment_in_a_checkout_are_not_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python -m venv`` before Python 3.13 writes no rule that ignores the
    environment it makes: the interpreter says where its packages are."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    bench = tmp_path / "bench.py"
    hidden = tmp_path / ".venv" / "lib" / "python3" / "site-packages" / "package.py"
    rooted = tmp_path / "lib" / "python3" / "site-packages" / "package.py"
    for file in (bench, hidden, rooted):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("\n")

    def project(prefix: Path, packages: Path) -> set[Path]:
        monkeypatch.setattr(sys, "prefix", str(prefix))
        monkeypatch.setattr(sys, "exec_prefix", str(prefix))
        monkeypatch.setattr(site, "getsitepackages", lambda: [str(packages)])
        return pretuned_codegen.project_files(tmp_path, [bench, hidden, rooted])

    assert project(tmp_path / ".venv", hidden.parent) == {bench, rooted}
    # An environment made in the checkout's root: its packages, not the
    # checkout.
    assert project(tmp_path, rooted.parent) == {bench, hidden}
    # An interpreter that the checkout is installed under hides none of it.
    outside = tmp_path.parent
    assert project(outside, outside / "lib") == {bench, hidden, rooted}
    # The interpreter that an environment is made from, kept in the checkout.
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / ".venv"))
    assert project(outside, outside / "lib") == {bench, rooted}


def test_normalized_source_drops_origin_comments_and_the_source_hash() -> None:
    code = (
        "x = 1\n"
        "    # src[a.py:3]: y = f(x)  # a comment of the kernel\n"
        "\t# src[a.py:3-9]: ...\n"
        "    y = 2  # src[ is no origin comment in the middle of a line\n"
        "_helion_cute_source_hash = '0a1b'\n"
    )
    assert pretuned_codegen.normalize_source(code) == (
        "x = 1\n"
        "    y = 2  # src[ is no origin comment in the middle of a line\n"
        "_helion_cute_source_hash = '<hash>'\n"
    )
    assert pretuned_codegen.source_digest(code) == pretuned_codegen.source_digest(
        "x = 1\n    y = 2  # src[ is no origin comment in the middle of a line\n"
        "_helion_cute_source_hash = 'ffff'\n"
    )


def test_a_module_is_imported_under_the_name_the_benchmark_gave_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    directory = tmp_path / "bench" / "family"
    directory.mkdir(parents=True)
    (directory / "kmod.py").write_text("import ksibling\nNAME = __name__\n")
    (directory / "ksibling.py").write_text("NAME = __name__\n")
    (directory / "kother.py").write_text("NAME = __name__\n")
    load = pretuned_codegen.import_module_as
    file = "bench/family/kmod.py"
    with patch.dict(sys.modules):
        # A private flat name: by its path, as pretuned_kernels/run.py does.
        # Its sibling import fails without the directory on the path.
        with pytest.raises(ModuleNotFoundError):
            load(tmp_path, file, "_helion_pretuned_run_kmod")
        del sys.modules["_helion_pretuned_run_kmod"]
        # The bare name: found through its directory, which goes on the path.
        bare = load(tmp_path, "bench/family/ksibling.py", "ksibling")
        assert bare.NAME == "ksibling" and str(directory) in sys.path
        private = load(tmp_path, file, "_helion_pretuned_run_kmod")
        assert private.NAME == "_helion_pretuned_run_kmod"
        assert load(tmp_path, file, "_helion_pretuned_run_kmod") is private
        # A package path: from the directory it is relative to.
        package = load(tmp_path, "bench/family/kother.py", "family.kother")
        assert package.NAME == "family.kother"
        assert str(tmp_path / "bench") in sys.path
        with pytest.raises(AssertionError, match="not"):
            load(tmp_path, "bench/family/kother.py", "ksibling")
        with pytest.raises(AssertionError, match="outside the checkout"):
            load(tmp_path, "../kmod.py", "kmod")
    assert (
        pretuned_codegen.registered_module("softmax") == "_helion_pretuned_run_softmax"
    )


def test_the_helion_modules_of_a_source_are_its_imports() -> None:
    code = textwrap.dedent(
        """
        import torch
        import helion.language as hl
        from helion.runtime import default_launcher as _default_launcher
        from helion.runtime.triton import helpers as helion_triton_helpers
        from helionx import other
        """
    )
    modules = pretuned_codegen.helion_imports(code)
    assert modules == [
        "helion.language",
        "helion.runtime",
        "helion.runtime.default_launcher",
        "helion.runtime.triton",
        "helion.runtime.triton.helpers",
    ]
    files = {m: pretuned_codegen.module_file(REPO_ROOT, m) for m in modules}
    assert files["helion.runtime.default_launcher"] is None  # a function
    assert files["helion.runtime"] == REPO_ROOT / "helion/runtime/__init__.py"
    assert files["helion.runtime.triton.helpers"] == (
        REPO_ROOT / "helion/runtime/triton/helpers.py"
    )
    code = code.replace("from helionx import other\n", "")
    assert pretuned_codegen.imported_values(REPO_ROOT, code) == [
        hl,
        helion.runtime.default_launcher,
        importlib.import_module("helion.runtime.triton.helpers"),
    ]
    # A module's own source: its relative imports, inside a function as well.
    module = textwrap.dedent(
        """
        from .launch_descriptor import use_pdl
        from . import source_dependencies
        from .. import config

        def compile_with_options():
            from .standalone_launcher import _standalone_compile
        """
    )
    assert pretuned_codegen.helion_imports(module) == []
    assert pretuned_codegen.helion_imports(module, "helion.runtime.cute") == [
        "helion.runtime",
        "helion.runtime.config",
        "helion.runtime.cute",
        "helion.runtime.cute.launch_descriptor",
        "helion.runtime.cute.launch_descriptor.use_pdl",
        "helion.runtime.cute.source_dependencies",
        "helion.runtime.cute.standalone_launcher",
        "helion.runtime.cute.standalone_launcher._standalone_compile",
    ]


def test_a_launch_depends_on_what_its_source_imports_and_loads() -> None:
    dependencies = pretuned_codegen.launch_dependencies
    code = textwrap.dedent(
        """
        import triton.language as tl
        from torch._inductor.codecache import PyCodeCache as _cache
        import helion.language as hl
        from helion.runtime import default_launcher as _default_launcher
        stage = _cache.load('from torch._inductor.codecache import PyCodeCache\\n'
            'import helion.exc\\ninner = PyCodeCache.load("import helion.autotuner")\\n')
        x = tl.load("import helion.runtime.config")
        y = other.load("import helion.runtime.settings")
        """
    )
    # A module that the source loads from a literal is source too, as is what
    # that module loads; another call named load is not.
    loaded = (
        "from torch._inductor.codecache import PyCodeCache\nimport helion.exc\n"
        'inner = PyCodeCache.load("import helion.autotuner")\n'
    )
    assert pretuned_codegen.generated_sources(code)[1:] == [
        loaded,
        "import helion.autotuner",
    ]
    # The launcher that the source imports hands the launch on: the module
    # of the function that it calls counts with it.
    assert dependencies(REPO_ROOT, code, "triton") == [
        "helion._compiler.host_tensor_placeholders",
        "helion.autotuner",
        "helion.exc",
        "helion.language",
        "helion.runtime",
        "helion.runtime.triton.launcher",
    ]
    # The module that defines an imported name counts beside the one that the
    # name is imported from; a name that is no module is not listed.
    assert dependencies(REPO_ROOT, "from helion import Config\n", "triton") == [
        "helion",
        "helion.runtime.config",
    ]


def test_the_functions_that_a_function_calls_are_those_it_names() -> None:
    def helper() -> int:
        return 1

    namespace = {"helper": helper, "constant": 3, "kind": int}
    source = textwrap.dedent(
        """
        def direct():
            return helper() + constant

        def nested():
            return [(lambda: helper())() for _ in range(kind(2))]

        def none():
            return len("no global function")
        """
    )
    exec(source, namespace)
    called = pretuned_codegen._called_functions
    assert list(called(namespace["direct"])) == [helper]
    assert list(called(namespace["nested"])) == [helper]
    assert list(called(namespace["none"])) == []


def _modules(sources: tuple[tuple[str, str], ...] | None) -> set[str]:
    assert sources is not None
    return {pretuned_codegen._module_name(relative) for relative, _digest in sources}


def _key_modules() -> set[str]:
    """The module that computes the CuTe runtime's key, and those that its
    source imports."""
    names = pretuned_codegen.helion_imports(
        Path(compile_cache.__file__).read_text(), "helion.runtime.cute"
    )
    modules = {name for name in names if pretuned_codegen.module_file(REPO_ROOT, name)}
    return {compile_cache.__name__, *modules}


def test_the_module_that_keys_a_cute_kernel_imports_what_compiles_it() -> None:
    # Where the key's other parts come from and, imported inside the function
    # that compiles, the module that turns a launch's option string into the
    # options that the DSL compiles under.
    assert _key_modules() >= {
        "helion.runtime.cute.compile_cache",
        "helion.runtime.cute.launch_descriptor",
        "helion.runtime.cute.source_dependencies",
        "helion.runtime.cute.standalone_launcher",
    }


def test_a_cute_launch_depends_on_what_the_runtime_keys_its_kernel_on() -> None:
    def dependencies(code: str) -> set[str]:
        return set(pretuned_codegen.launch_dependencies(REPO_ROOT, code, "cute"))

    name = pretuned_codegen._module_name
    assert name("runtime/cute/launcher.py") == "helion.runtime.cute.launcher"
    assert name("runtime/cute/host_wrappers/__init__.py") == (
        "helion.runtime.cute.host_wrappers"
    )
    # Every CuTe kernel: the launcher and the emitters that write its wrapper,
    # and the modules that compute the key's other parts: the compile options
    # with the runtime's defaults, the launch's shared memory and form.
    common = _modules(source_dependencies.wrapper_source_dependencies(()))
    common |= _key_modules()
    assert {
        "helion.runtime.cute.launcher",
        "helion.runtime.cute.host_wrappers.flash",
        "helion.runtime.cute.host_wrappers.tcgen05",
    } <= common
    assert dependencies("import helion.exc\n") == {"helion.exc"} | common
    # The Triton launch of the same source has none of them.
    assert pretuned_codegen.launch_dependencies(
        REPO_ROOT, "import helion.exc\n", "triton"
    ) == ["helion.exc"]
    # The kinds that the source declares for its kernels, and its checks.
    table = source_dependencies.wrapper_dependencies()
    kind = next(
        kind
        for kind, emitter in sorted(HOST_WRAPPER_EMITTERS.items())
        if emitter.namespace is None
        and set(table.get(kind, ())) - set(table["resident_reduction"])
    )
    declared = (
        "def k(): pass\n"
        f"k._helion_cute_wrapper_plans = [{{'kind': {kind!r}, 'm_size': 4}}]\n"
        "k._helion_cute_helper_kinds = ('resident_reduction',)\n"
    )
    keyed = _key_modules() | _modules(
        source_dependencies.wrapper_source_dependencies([kind, "resident_reduction"])
    )
    assert keyed > common
    assert dependencies(declared) == keyed
    assert dependencies("k._helion_cute_sass_checks = ()\n") == common
    assert dependencies("k._helion_cute_sass_checks = ('a rule',)\n") == common | {
        "helion.runtime.cute.sass_check"
    }
    # A kernel in a module that the source loads declares them as well.
    loaded = (
        "from torch._inductor.codecache import PyCodeCache\n"
        f"stage = PyCodeCache.load({declared!r})\n"
    )
    assert dependencies(loaded) == keyed
    # A plan that is no literal cannot be read without running the source.
    with pytest.raises(ValueError, match="malformed"):
        dependencies("k._helion_cute_wrapper_plans = [plan()]\n")


@skipUnlessBackends(["cute"])
def test_a_cute_launch_depends_on_the_helpers_that_its_kernel_reaches() -> None:
    """The helper modules import the CuTe DSL, which this backend's lanes have."""
    code = "from helion._compiler.cute.full_sum_runtime import full_sum_kernel\n"
    found = set(pretuned_codegen.launch_dependencies(REPO_ROOT, code, "cute"))
    # The helper module, and what the runtime's walk reaches from it.
    module = importlib.import_module("helion._compiler.cute.full_sum_runtime")
    reached = _modules(source_dependencies.referenced_helper_sources({"m": module}))
    assert "helion._compiler.cute.full_sum_runtime" in reached <= found
    # The module registers an external device kernel: the sources of its kind.
    table = source_dependencies.wrapper_dependencies()
    registered = {pretuned_codegen._module_name(s) for s in table["full_host_sum"]}
    assert "helion.runtime.cute.full_sum" in registered <= found
    common = _modules(source_dependencies.wrapper_source_dependencies(()))
    common |= _key_modules()
    assert found == reached | registered | common


def test_a_code_digest_ignores_comments_and_docstrings() -> None:
    digest = pretuned_codegen.code_digest
    plain = "def f(x):\n    return x + 1\n"
    documented = (
        '"""Module."""\n# note\ndef f(x):\n    """Add one."""\n    return x + 1\n'
    )
    assert digest(plain) != digest("def f(x):\n    return x + 2\n")
    assert digest('def f(x):\n    """Add."""\n    return x + 1\n') == digest(
        'def f(x):\n    """Add one."""\n    return x + 1\n'
    )
    # A docstring is a statement: with and without one are different bodies,
    # so only its text is ignored.
    assert digest(documented) != digest(plain)
    # A string that is not a docstring is code.
    assert digest("def f():\n    x = 1\n    'a'\n") != digest(
        "def f():\n    x = 1\n    'b'\n"
    )


def _row(
    key: str,
    sha: str | None,
    *,
    error: str | None = None,
    imports: tuple[str, ...] = ("helion.runtime", "helion.runtime.x"),
) -> dict[str, object]:
    row: dict[str, object] = {"id": key, "function": "a.py::k", "args": "", "config": 0}
    if error is not None:
        row["error"] = error
    else:
        row.update(sha256=sha, imports=list(imports))
    return row


def _index(rows: list[dict[str, object]], **extra: object) -> dict[str, object]:
    index: dict[str, object] = {
        "kernel": "k",
        "files": {"k.py": "f"},
        "modules": {"helion.runtime": "r", "helion.runtime.x": "x"},
        "launches": rows,
    }
    index.update(extra)
    return index


def test_launches_are_classified_from_the_two_renders() -> None:
    base = _index(
        [
            _row("0000", "a"),
            _row("0001", "a"),
            _row("0002", None, error="E: both"),
            _row("0003", None, error="E: base only"),
            _row("0004", "a"),
            _row("0005", None, error="E: one"),
        ]
    )
    head = _index(
        [
            _row("0000", "a"),
            _row("0001", "b"),
            _row("0002", None, error="E: both"),
            _row("0003", "a"),
            _row("0004", None, error="E: head only"),
            _row("0005", None, error="E: another"),
            _row("0006", "a"),
        ]
    )
    # The record holds eight launches: the last is in neither render.
    result = pretuned_codegen.compare_kernel("k", 8, base, head)
    assert result.same == 1
    assert result.different == ["0001"]
    assert result.fail_alike == ["0002", "0007"]
    assert result.fail_unlike == ["0005"]
    assert result.fail_base == ["0003", "0006"]
    assert result.fail_head == ["0004"]
    assert result.helper == [] and result.notes == [] and result.unrendered == []
    assert result.launches == 8 and result.changed

    alike = pretuned_codegen.compare_kernel(
        "k",
        2,
        _index([_row("0000", "a"), _row("0001", None, error="E")]),
        _index([_row("0000", "a"), _row("0001", None, error="E")]),
    )
    assert (alike.same, alike.fail_alike, alike.changed) == (1, ["0001"], False)
    for group in ("fail_unlike", "fail_base", "fail_head", "different", "helper"):
        one = pretuned_codegen.KernelComparison("k", 1, **{group: ["0000"]})
        assert one.changed and not one.incomplete, group


def test_a_source_over_code_that_was_not_found_is_not_compared() -> None:
    compare = pretuned_codegen.compare_kernel
    unresolved = {**_row("0000", "a"), "unresolved": "AssertionError: no source"}
    del unresolved["imports"]
    for base, head in (
        (_index([unresolved]), _index([_row("0000", "a")])),
        (_index([_row("0000", "a")]), _index([unresolved])),
    ):
        result = compare("k", 1, base, head)
        # Neither the same nor different: what the source is built over in
        # one of the checkouts is not known.
        assert (result.same, result.unresolved) == (0, ["0000"])
        assert result.incomplete and not result.changed
    # Its source still counts: another source is a difference.
    result = compare("k", 1, _index([_row("0000", "b")]), _index([unresolved]))
    assert result.different == ["0000"] and not result.incomplete


def test_a_kernel_that_the_base_does_not_have_is_new() -> None:
    compare = pretuned_codegen.compare_kernel
    rows = [
        _row("0000", "a"),
        _row("0001", None, error="E"),
        {**_row("0002", "a"), "unresolved": "E"},
        _row("0003", None, error="E"),
    ]
    # The record says of the fourth launch, and of the fifth, which is in no
    # render, that they do not render on CPU.
    result = compare("k", 6, None, _index(rows), {"0003", "0004"})
    # Nothing to compare with: no launch is the same or different. Those
    # that do not render here are named.
    assert result.new and not result.changed
    assert (result.same, result.fail_head) == (1, ["0001", "0005"])
    assert result.fail_recorded == ["0003", "0004"]
    assert result.unresolved == ["0002"] and result.incomplete
    # The third launch rendered as well: only what it is built over is unknown.
    assert result.notes == [
        "new in this checkout, the base has no such kernel: 2 of 6 launches render"
    ]
    missing = {"kernel": "k", "error": "ImportError: k", "launches": []}
    failed = compare("k", 4, None, missing)
    assert failed.new and failed.unrendered == ["this checkout"]


def test_the_launches_of_a_new_kernel_have_to_render() -> None:
    compare = pretuned_codegen.compare_kernel
    head = _index([_row("0000", "a"), _row("0001", None, error="E")])
    # A launch does not render, and its record does not say so: the kernel
    # has no base to fail alike in, and this is no pass.
    broken = compare("k", 2, None, head)
    assert (broken.same, broken.fail_head) == (1, ["0001"])
    assert broken.broken and broken.incomplete and not broken.changed
    assert broken.notes == [
        "new in this checkout, the base has no such kernel: 1 of 2 launches render"
    ]
    # One that is on record as not rendering on CPU may fail, as it will in
    # both checkouts once this one is the base.
    known = compare("k", 2, None, head, {"0001"})
    assert (known.same, known.fail_recorded, known.fail_head) == (1, ["0001"], [])
    assert not known.broken and not known.incomplete and not known.changed
    # What the record says does not excuse a launch of a kernel that the
    # base has: it renders there.
    base = _index([_row("0000", "a"), _row("0001", "a")])
    regressed = compare("k", 2, base, head, {"0001"})
    assert regressed.fail_head == ["0001"] and regressed.fail_recorded == []
    assert regressed.changed and not regressed.broken and not regressed.incomplete


def test_the_same_source_over_changed_code_is_not_the_same() -> None:
    compare = pretuned_codegen.compare_kernel
    note = "same source over modules that differ: helion.runtime.x"
    base = _index([_row("0000", "a")])
    head = _index(
        [_row("0000", "a")], modules={"helion.runtime": "r", "helion.runtime.x": "y"}
    )
    result = compare("k", 1, base, head)
    assert (result.same, result.helper, result.changed) == (0, ["0000"], True)
    assert result.notes == [note]
    # A module that no launch of the kernel depends on does not count.
    head["modules"] = {"helion.runtime": "r", "helion.runtime.x": "x", "helion.z": "1"}
    assert not compare("k", 1, base, head).changed
    # A module that only one checkout has differs, whichever checkout it is:
    # the launch depends on it there.
    without = _index(
        [_row("0000", "a", imports=("helion.runtime",))],
        modules={"helion.runtime": "r"},
    )
    for old, new in ((base, without), (without, base)):
        result = compare("k", 1, old, new)
        assert (result.same, result.helper) == (0, ["0000"])
        assert result.notes == [note]


def test_a_kernel_that_a_checkout_did_not_render_is_not_compared() -> None:
    compare = pretuned_codegen.compare_kernel
    rows = [_row("0000", "a"), _row("0001", "a")]
    missing = {"kernel": "k", "error": "ModuleNotFoundError: k", "launches": []}
    for base, head, side in (
        (missing, _index(rows), "base"),
        (_index(rows), missing, "this checkout"),
    ):
        result = compare("k", 2, base, head)
        # Its launches are neither the same nor different: they are unknown.
        assert result.unrendered == [side] and result.launches == 2
        assert result.same == 0 and not result.changed
        assert result.notes == [f"{side} did not render: ModuleNotFoundError: k"]
    assert compare("k", 2, missing, missing).unrendered == ["base", "this checkout"]
    edited = compare(
        "k", 1, _index(rows[:1], files={"k.py": "g"}), _index([_row("0000", "b")])
    )
    assert edited.different == ["0000"]
    assert edited.notes == ["the benchmark's own files differ between the checkouts"]


def test_diffs_are_grouped_by_what_changed(tmp_path: Path) -> None:
    sources = {
        "0000": ("a = 1\nb = 2\nc = 3\n", "a = 1\nb = 5\nc = 3\n"),
        "0001": ("z = 0\nb = 2\n", "z = 0\nb = 5\n"),
        "0002": ("b = 2\n", "b = 7\n"),
    }
    for key, (before, after) in sources.items():
        for side, text in (("base", before), ("head", after)):
            path = tmp_path / side / "k" / f"{key}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    comparison = pretuned_codegen.KernelComparison(
        "k", 4, same=1, different=list(sources)
    )
    groups = pretuned_codegen.write_diffs(
        comparison, tmp_path / "base", tmp_path / "head", tmp_path / "diffs"
    )
    assert sorted(groups.values()) == [["0000", "0001"], ["0002"]]
    diff = (tmp_path / "diffs" / "k" / "0000.diff").read_text()
    assert "-b = 2" in diff and "+b = 5" in diff

    text = pretuned_codegen.report(
        [comparison, pretuned_codegen.KernelComparison("same", 4, same=4)],
        {"k": groups},
        ["NOTE: n"],
        tmp_path,
    )
    assert "differ, change" in text and f"{tmp_path}/diffs/k/0000.diff" in text
    # The diffs of an earlier run in the same directory are not this run's.
    comparison.different = ["0002"]
    pretuned_codegen.write_diffs(
        comparison, tmp_path / "base", tmp_path / "head", tmp_path / "diffs"
    )
    assert [p.name for p in (tmp_path / "diffs" / "k").iterdir()] == ["0002.diff"]
    # The notices, what to do next, and the verdict as the last line.
    assert text.splitlines()[-6] == "NOTE: n"
    assert text.splitlines()[-5:-1] == pretuned_codegen.next_steps(["k"])
    assert text.splitlines()[-1] == (
        "DIFFERENT: 5 of 8 launches are the same in both checkouts; "
        "1 of 2 kernels differ: k (limited coverage, see notes above)"
    )


def test_the_verdict_says_what_was_compared() -> None:
    def verdict(*comparisons: object) -> str:
        return pretuned_codegen.report(
            list(comparisons),  # type: ignore[arg-type]
            {},
            [],
            Path("out"),
        ).splitlines()[-1]

    alike = pretuned_codegen.KernelComparison("k", 4, same=3, fail_alike=["0003"])
    text = pretuned_codegen.report([alike], {}, [], Path("out"))
    assert "    fail in both checkouts alike: 1 (0003)" in text.splitlines()
    assert verdict(alike) == (
        "IDENTICAL: 3 of 4 launches of 1 kernels are the same in both checkouts "
        "(1 fail to render in both alike)"
    )
    # The same source over other modules is a difference.
    modules = pretuned_codegen.KernelComparison("m", 2, same=1, helper=["0001"])
    assert verdict(alike, modules) == (
        "DIFFERENT: 4 of 6 launches are the same in both checkouts; "
        "1 of 2 kernels differ: m"
    )
    # A kernel without a render in one checkout is no difference and no pass.
    unknown = pretuned_codegen.KernelComparison("u", 5, unrendered=["base"])
    assert verdict(alike, unknown) == (
        "INCOMPLETE: 3 of 9 launches are the same in both checkouts; "
        "1 of 2 kernels were not rendered: u"
    )
    assert verdict(alike, modules, unknown) == (
        "INCOMPLETE: 4 of 11 launches are the same in both checkouts; "
        "1 of 3 kernels were not rendered: u; 1 of 3 kernels differ: m"
    )
    for label, group in (
        ("fail in both checkouts, each in its own way", "fail_unlike"),
        ("render in this checkout only", "fail_base"),
        ("render in base only", "fail_head"),
    ):
        one = pretuned_codegen.KernelComparison("k", 1, **{group: ["0000"]})
        lines = pretuned_codegen.report([one], {}, [], Path("out")).splitlines()
        assert f"    {label}: 1 (0000)" in lines
        assert lines[-1].startswith("DIFFERENT: 0 of 1 launches")
    # A launch whose source is the same over code that was not found is no
    # pass either.
    unresolved = pretuned_codegen.KernelComparison("r", 2, same=1, unresolved=["0001"])
    text = pretuned_codegen.report([alike, unresolved], {}, [], Path("out"))
    assert "    same source, over code that could not be found: 1 (0001)" in text
    assert text.splitlines()[-1] == (
        "INCOMPLETE: 4 of 6 launches are the same in both checkouts; the code "
        "behind the source of some launches could not be found: r"
    )
    # A kernel that is new here is named, and none of its launches counts as
    # the same or as different. One that is on record as not rendering on
    # CPU may fail.
    new = pretuned_codegen.KernelComparison(
        "n", 3, same=2, fail_recorded=["0002"], new=True
    )
    text = pretuned_codegen.report([alike, new], {}, [], Path("out"))
    assert (
        "    do not render on CPU, as their record says: 1 (0002)" in text.splitlines()
    )
    assert any(
        line.split() == ["n", "3", "new", "0", "0", "1"] for line in text.splitlines()
    )
    assert text.splitlines()[-1] == (
        "IDENTICAL: 3 of 4 launches of 1 kernels are the same in both checkouts "
        "(1 fail to render in both alike); new in this checkout: n"
    )
    # Its other launches have to render: one that does not is no pass.
    broken = pretuned_codegen.KernelComparison(
        "b", 3, same=2, fail_head=["0002"], new=True
    )
    text = pretuned_codegen.report([alike, broken], {}, [], Path("out"))
    assert "    do not render: 1 (0002)" in text.splitlines()
    assert text.splitlines()[-1] == (
        "INCOMPLETE: 3 of 4 launches are the same in both checkouts; launches "
        "of a kernel that is new in this checkout do not render: b; new in "
        "this checkout: b"
    )


def test_a_difference_says_what_to_do_next() -> None:
    def report(*comparisons: object) -> list[str]:
        return pretuned_codegen.report(
            list(comparisons),  # type: ignore[arg-type]
            {},
            [],
            Path("out"),
        ).splitlines()

    alike = pretuned_codegen.KernelComparison("k", 4, same=4)
    source = pretuned_codegen.KernelComparison("s", 2, same=1, different=["0001"])
    modules = pretuned_codegen.KernelComparison("m", 2, same=1, helper=["0001"])
    unknown = pretuned_codegen.KernelComparison("u", 5, unrendered=["base"])
    # Nothing to do when every launch is the same.
    lines = report(alike)
    assert lines[-1].startswith("IDENTICAL: ")
    assert not any(line.startswith("NEXT:") for line in lines)
    # The kernels that differ, by source or by the code behind it, in the
    # command that measures them, and what to do without their GPU. The
    # paragraph claims what a comparison on CPU shows and no more: launches
    # that differ, which may compile other code. The command is the nightly
    # benchmark's: on the GPU of the records, and without HELION_BACKEND,
    # which a kernel whose decorator names no backend would follow.
    lines = report(alike, source, modules)
    assert lines[-1].startswith("DIFFERENT: ")
    assert lines[-1].endswith("2 of 3 kernels differ: s, m")
    paragraph = lines[-5:-1]
    assert paragraph == pretuned_codegen.next_steps(["s", "m"], "b200")
    assert "does not establish a slowdown" in paragraph[0]
    assert "same idle B200" in paragraph[1]
    assert paragraph[2].strip() == (
        "env -u HELION_BACKEND python pretuned_kernels/run.py --kernels s,m --output artifacts/pretuned-$(date +%s).json"
    )
    assert "unmeasured kernels" in paragraph[3]
    assert sum(line.startswith("NEXT:") for line in lines) == 1
    # A comparison that could not be made asks for that first, of the kernels
    # that were not compared, and keeps what differs already as work to do.
    lines = report(alike, source, unknown)
    assert lines[-1].startswith("INCOMPLETE: ")
    assert lines[-1].endswith("1 of 3 kernels differ: s")
    assert lines[-2] == (
        "NEXT: this is no pass. Fix what keeps these kernels from being "
        "compared, and compare again: u. The kernels that differ already (s) "
        "stay to be covered; the complete comparison says how."
    )
    assert not any("pretuned_kernels/run.py" in line for line in lines)
    assert sum(line.startswith("NEXT:") for line in lines) == 1
    lines = report(alike, unknown)
    assert lines[-2] == (
        "NEXT: this is no pass. Fix what keeps these kernels from being "
        "compared, and compare again: u."
    )


class _FakeBound:
    """What the recorder reads of a bound kernel."""

    def __init__(self, kernel: object) -> None:
        self.kernel = kernel
        self.env = SimpleNamespace(backend=SimpleNamespace(name="triton"))


def test_pointer_tables_keep_aliases_and_alignment_only() -> None:
    address = (1 << 46) + 128
    table = torch.tensor([[address, address + 4096, address]])
    args = pretuned_codegen.describe_arguments((table, address, address))
    stable = pretuned_codegen._stable_arguments(
        ["direct_pointers", "ptr", "size"], args
    )
    a, b, c = stable[0]["values"][0]
    assert a == c == stable[1] and a != b
    assert a % 4096 == b % 4096 == 128
    assert a != address and stable[2] == address
    # In the Dist-MoE tables even a scalar named "arena" can be a pointer.
    assert pretuned_codegen._stable_arguments(
        ["arena", "private_in", "stride"],
        [address, address, 4096],
        module="helion.dist_moe.kernels.example",
    ) == [a, a, 4096]


def test_record_distinguishes_scalar_types_and_signed_zero() -> None:
    recorder = pretuned_codegen.Recorder(REPO_ROOT)
    fake = _FakeBound(_scaled_add)
    recorder.bind(fake, (torch.zeros(4),))
    values = (True, 1, False, 0, -0.0, 0.0)
    for value in (*values, *reversed(values)):
        recorder.compile(fake, {"value": value}, launched=True)
    launches, configs, skipped = recorder.result()
    assert not skipped
    assert [row["config"] for row in launches] == list(range(len(values)))
    assert [json.dumps(cfg["value"]) for cfg in configs] == list(
        map(json.dumps, values)
    )


def test_unsupported_arguments_are_released() -> None:
    recorder = pretuned_codegen.Recorder(REPO_ROOT)

    def bind() -> weakref.ReferenceType[torch.Tensor]:
        value = torch.ones(2)
        recorder.bind(_FakeBound(_scaled_add), (value, object()))
        return weakref.ref(value)

    reference = bind()
    gc.collect()
    assert reference() is None


def test_record_uses_the_nightly_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELION_AUTOTUNE_EFFORT", "none")
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("HELION_CUTLASS_GROUPED_GEMM_SOURCE", "/cutlass")
    monkeypatch.setenv("HELION_DEEPGEMM_ROOT", "/deepgemm")
    env = pretuned_codegen._environment(REPO_ROOT)
    assert env["HELION_CUTLASS_GROUPED_GEMM_SOURCE"] == "/cutlass"
    assert env["HELION_DEEPGEMM_ROOT"] == "/deepgemm"
    assert "HELION_AUTOTUNE_EFFORT" not in env and "HELION_AOT_MODE" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_rebuild_a_local_preset_from_the_examples_function() -> None:
    recorder = pretuned_codegen.Recorder(REPO_ROOT)
    with recorder.installed():
        preset = helion.kernel(
            _scaled_add.fn,
            config=helion.Config(**_FIXED_CONFIG),
            backend="cute",
            static_shapes=False,
            fast_math=True,
            ref_mode=RefMode.OFF,
            cute_structural_policy=helion.Settings(
                backend="cute"
            ).get_cute_structural_policy(),
        )
        fake = _FakeBound(preset)
        recorder.bind(fake, (torch.zeros(8), torch.ones(8), 2.0))
        recorder.compile(fake, _FIXED_CONFIG, launched=True)
    launches, configs, skipped = recorder.result()
    assert not skipped
    (launch,) = json.loads(json.dumps(launches))
    rebuilt = pretuned_codegen._rebuild_kernel(
        sys.modules[launch["module"]],
        launch["function"][1],
        launch["factory"],
        configs[0],
    )
    assert rebuilt.fn is preset.fn
    assert rebuilt.cute_structural_policy == preset.cute_structural_policy
    assert rebuilt.settings.static_shapes is False and rebuilt.settings.fast_math
    assert (
        rebuilt.settings.backend == "cute" and rebuilt.settings.ref_mode is RefMode.OFF
    )
    assert rebuilt.configs == preset.configs


def test_the_recorder_keeps_launches_and_drops_a_search(tmp_path: Path) -> None:
    module_path = tmp_path / "bench" / "mod.py"
    module_path.parent.mkdir()
    module_path.write_text(
        "from types import SimpleNamespace\n"
        "def fn(): pass\n"
        "kernel = SimpleNamespace(fn=fn)\n"
        "searched = SimpleNamespace(fn=fn)\n"
        "def make(): return SimpleNamespace(fn=fn)\n"
    )
    spec = importlib.util.spec_from_file_location("_recorder_test_mod", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"_recorder_test_mod": module}):
        spec.loader.exec_module(module)
        recorder = pretuned_codegen.Recorder(tmp_path)
        small, large = torch.zeros(4), torch.zeros(8)

        def bound(kernel: object, *args: object) -> _FakeBound:
            fake = _FakeBound(kernel)
            recorder.bind(fake, args)
            return fake

        chosen = helion.Config(block_sizes=[4])
        other = {"block_sizes": [8]}
        for _ in range(3):  # the same launch again is one launch
            recorder.compile(bound(module.kernel, small), chosen, launched=True)
        recorder.compile(bound(module.kernel, large), other, launched=True)
        # Compiled without being set: a launch too, unless it was set as well.
        recorder.compile(bound(module.kernel, small), other, launched=False)
        recorder.compile(bound(module.kernel, small), chosen, launched=False)
        # One tensor twice is another binding than two tensors of its shape.
        recorder.compile(bound(module.kernel, small, small), chosen, launched=True)
        recorder.compile(
            bound(module.kernel, small, small.clone()), chosen, launched=True
        )
        # A kernel that is bound in inference mode is another launch as well.
        with torch.inference_mode():
            recorder.compile(bound(module.kernel, small), chosen, launched=True)
        searched = bound(module.searched, small)
        for size in range(pretuned_codegen._SEARCH_CONFIGS + 1):
            recorder.compile(searched, {"block_sizes": [2**size]}, launched=False)
        recorder.compile(bound(module.make(), small), chosen, launched=True)
        recorder.compile(bound(module.kernel, object()), chosen, launched=True)
        launches, configs, skipped = recorder.result()
    small_arg = {"shape": [4], "dtype": "float32"}
    large_arg = {"shape": [8], "dtype": "float32"}
    assert configs == [{"block_sizes": [4]}, {"block_sizes": [8]}]
    assert launches == [
        {
            "function": ["bench/mod.py", "kernel"],
            "module": "_recorder_test_mod",
            "backend": "triton",
            "args": args,
            "config": config,
            **extra,
        }
        for args, config, extra in (
            ([small_arg], 0, {}),
            ([large_arg], 1, {}),
            ([{**small_arg, "same": 0}, {**small_arg, "same": 0}], 0, {}),
            ([small_arg, small_arg], 0, {}),
            ([small_arg], 0, {"inference": True}),
            ([small_arg], 1, {}),
        )
    ]
    reasons = {item["function"]: item["reason"] for item in skipped}
    assert sorted(reasons) == ["bench/mod.py::kernel", "bench/mod.py::searched", "fn"]
    assert "not a global of a module" in reasons["fn"]
    assert reasons["bench/mod.py::kernel"] == "takes an argument of type object"
    assert reasons["bench/mod.py::searched"].startswith("9 configs compiled")


def test_a_launch_keeps_the_helion_variables_its_benchmark_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_AMBIENT", "1")
    monkeypatch.setenv("HELION_DROPPED", "1")
    monkeypatch.setenv("OTHER", "1")
    recorder = pretuned_codegen.Recorder(REPO_ROOT)
    fake = _FakeBound(_scaled_add)
    recorder.bind(fake, (torch.zeros(4),))
    recorder.compile(fake, {"block_sizes": [4]}, launched=True)
    monkeypatch.setenv("HELION_CUTE_MMA_IMPL", "tcgen05")
    monkeypatch.setenv("OTHER", "2")
    monkeypatch.delenv("HELION_DROPPED")
    recorder.compile(fake, {"block_sizes": [4]}, launched=True)
    launches, _configs, _skipped = recorder.result()
    assert [launch.get("env") for launch in launches] == [
        None,
        {"HELION_CUTE_MMA_IMPL": "tcgen05", "HELION_DROPPED": None},
    ]
    monkeypatch.setenv("HELION_DROPPED", "again")
    monkeypatch.delenv("HELION_CUTE_MMA_IMPL")
    with pretuned_codegen.launch_environment(launches[1]["env"]):
        assert os.environ["HELION_CUTE_MMA_IMPL"] == "tcgen05"
        assert "HELION_DROPPED" not in os.environ
        assert os.environ["HELION_AMBIENT"] == "1"
    assert os.environ["HELION_DROPPED"] == "again"
    assert "HELION_CUTE_MMA_IMPL" not in os.environ


def test_recorder_omits_only_the_default_matmul_epilogue() -> None:
    kernel = import_example("matmul").matmul
    args = (torch.zeros(32, 32), torch.zeros(32, 32))
    recorder = pretuned_codegen.Recorder(REPO_ROOT)
    with recorder.installed():
        default = cpu_bind(kernel, args)
        custom = cpu_bind(kernel, (*args, lambda acc, tile: acc + 1))
    config = {"block_sizes": [32, 32, 32]}
    for bound in (default, custom):
        recorder.compile(bound, config, launched=True)
    launches, _, skipped = recorder.result()
    (launch,) = launches
    assert launch["args"] == pretuned_codegen.describe_arguments(args)
    (skip,) = skipped
    assert "type function" in skip["reason"]


def test_the_installed_recorder_sees_binds_and_compiles() -> None:
    """The hooks over the real BoundKernel: a bind describes its arguments; a
    config that is set is one launch, not a second one for the compile inside
    it; a config that is only compiled is one too, and so is the kernel's own
    config that a bare compile takes; each keeps a digest of the source
    rendered for it; a compile that fails is no launch."""
    compiled: list[object] = []

    def install_config(bound: BoundKernel, config: object, **kwargs: bool) -> None:
        bound.compile_config(config)

    def compile_config(bound: BoundKernel, config: object = None) -> None:
        if config == {"block_sizes": [1]}:
            raise RuntimeError("does not compile")
        compiled.append(config)
        if config is not None and len(compiled) < 4:
            bound.to_code(config)

    def to_code(bound: BoundKernel, config: object = None) -> str:
        return f"    # src[a.py:1]: x\nsource = {dict(config)!r}\n"  # type: ignore[call-overload]

    recorder = pretuned_codegen.Recorder(REPO_ROOT)
    args = (torch.zeros(64), torch.zeros(64), 0.5)
    with (
        patch.object(BoundKernel, "_install_config", install_config),
        patch.object(BoundKernel, "compile_config", compile_config),
        patch.object(BoundKernel, "to_code", to_code),
        recorder.installed(),
    ):
        bound = cpu_bind(_scaled_add, args)
        bound.set_config(helion.Config(block_sizes=[32]))
        bound.compile_config({"block_sizes": [16]})
        # Compiled before, so nothing is rendered: the launch keeps its digest.
        bound.set_config({"block_sizes": [16]})
        with pytest.raises(RuntimeError, match="does not compile"):
            bound.set_config({"block_sizes": [1]})
        assert bound.to_code({"block_sizes": [8]}).endswith("[8]}\n")  # no compile
        # A bare compile takes the config that the kernel was defined with.
        fixed = cpu_bind(_fixed_add, args)
        fixed.compile_config()
    assert len(compiled) == 4 and compiled[-1] is None
    launches, configs, skipped = recorder.result()
    assert skipped == []
    assert configs == [{"block_sizes": [32]}, {"block_sizes": [16]}, _FIXED_CONFIG]
    tensor = {"shape": [64], "dtype": "float32"}
    described = {
        "module": __name__,
        "backend": bound.env.backend.name,
        "args": [tensor, tensor, 0.5],
    }
    file = "test/test_pretuned_codegen.py"
    assert launches == [
        *(
            {
                "function": [file, "_scaled_add"],
                **described,
                "config": number,
                # The digest is of the source without its origin comments.
                "device_source": pretuned_codegen.source_digest(
                    f"source = {config!r}\n"
                )[:16],
            }
            for number, config in enumerate(configs[:2])
        ),
        {"function": [file, "_fixed_add"], **described, "config": 2},
    ]
    # Outside the context the hooks are gone.
    assert BoundKernel._install_config is not install_config
    assert "recording" not in BoundKernel.__init__.__name__


_TINY_KERNEL = """
from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel()
def tiny(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] OPERATOR y[tile]
    return out
"""


def _fake_checkout(
    root: Path, operator: str, *, record: bool, module_end: str = ""
) -> Path:
    """A checkout with this repository's helion and one pretuned kernel, whose
    module ends with ``module_end``."""
    (root / "scripts").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "scripts" / SCRIPT.name).write_text(SCRIPT.read_text())
    (root / "helion").symlink_to(REPO_ROOT / "helion")
    kernel = root / "pretuned_kernels" / "tiny"
    kernel.mkdir(parents=True)
    (kernel.parent / "run.py").write_text('KERNELS = [\n    "tiny",\n]\n')
    module = _TINY_KERNEL.replace("OPERATOR", operator) + module_end
    (kernel / "tiny.py").write_text(module)
    (kernel / "_helion_aot_tiny_cuda_sm100.py").write_text("# heuristic\n")
    if record:
        tensor = {"shape": [1024], "dtype": "float32"}
        launches = [
            {
                "function": ["pretuned_kernels/tiny/tiny.py", "tiny"],
                "module": pretuned_codegen.registered_module("tiny"),
                "backend": "triton",
                "args": [tensor, tensor],
                "config": number,
            }
            for number in (0, 1)
        ]
        contents: dict[str, object] = {"kernel": "tiny", "hardware": "b200"}
        contents["files"] = pretuned_codegen.file_digests(
            root, pretuned_codegen.benchmark_files(root, "tiny", launches, "b200")
        )
        contents["configs"] = [{"block_sizes": [64]}, {"block_sizes": [128]}]
        contents.update(launches=launches, skipped=[])
        pretuned_codegen.write_launches(
            pretuned_codegen.launches_path(kernel, "tiny", "b200"), contents
        )
    return root


@contextlib.contextmanager
def _forgetting_modules_of(checkout: Path) -> Iterator[None]:
    """Forget afterwards the modules that were imported from ``checkout``:
    another test's checkout has other modules under the same names. Every
    other module stays: a render imports the CuTe DSL where it is installed,
    and its native libraries do not load a second time."""
    try:
        yield
    finally:
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if isinstance(file, str) and Path(file).is_relative_to(checkout):
                del sys.modules[name]


def _compare(
    head: Path, base: Path, out: Path, *extra: str
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(head / "scripts" / SCRIPT.name), "compare"]
    command += ["--base-tree", str(base), "--out", str(out), "--jobs", "1", *extra]
    return subprocess.run(command, check=False, capture_output=True, text=True)


def test_a_record_renders_in_this_process_on_the_cpu_model(tmp_path: Path) -> None:
    """The render that ``compare`` runs in a process per kernel, here in this
    one, so that the pull request tier sees it when the CPU model stops
    applying (a device probe that it answers is renamed)."""
    # The kernel's module binds it when it is imported, as the launches will.
    bind = "\n\ntiny.bind((torch.zeros(1024), torch.zeros(1024)))\n"
    head = _fake_checkout(tmp_path / "head", "+", record=True, module_end=bind)
    path = pretuned_codegen.recorded_kernels(head, "b200")["tiny"]
    record = pretuned_codegen.read_launches(path)
    assert sorted(record["files"]) == [
        "pretuned_kernels/tiny/_helion_aot_tiny_cuda_sm100.py",
        "pretuned_kernels/tiny/tiny.py",
    ]
    # The first launch was bound in inference mode. A third launch fails,
    # with the checkout's path in what it says. A fourth renders, and what
    # its source is built over is then not found. A fifth has the binding,
    # the mode and the config of the fourth.
    record["launches"][0]["inference"] = True
    record["launches"].append(dict(record["launches"][1], config=0))
    record["launches"].append(dict(record["launches"][1], config=1))
    record["launches"].append(dict(record["launches"][1], config=1))
    probes: dict[str, object] = {}
    inference: list[bool] = []
    built: list[tuple[object, ...]] = []
    bound_kernels: list[BoundKernel] = []
    current: list[bool] = []
    own: list[bool] = []
    rendered = 0
    resolved = 0

    def build_arguments(items: list[object]) -> tuple[object, ...]:
        inference.append(torch.is_inference_mode_enabled())
        # Only this launch's arguments are kept, as the render keeps them.
        built[:] = [real_build_arguments(items)]
        return built[-1]

    def render_launch(*args: object) -> tuple[str, str]:
        nonlocal rendered
        probes["maxnreg"] = _compat.supports_maxnreg()
        probes["registers"] = config_spec._regs_per_block()
        probes["units"] = config_spec.num_compute_units()
        # The SMs of a persistent launch: all, those a kernel does not
        # reserve, and of those the ones that whole clusters take.
        device = torch.device("cuda:0")
        probes["workers"] = (
            helion.runtime.get_num_sm(device),
            helion.runtime.get_num_sm(device, reserved_sms=88),
            helion.runtime.get_num_sm(device, reserved_sms=8, cluster_size=16),
        )
        probes["atoms"] = mma_support.get_cute_mma_support().supported_impls
        # Which device a kernel's arguments are on is answered by a function:
        # a mock would keep the tensors of every launch.
        find_device = sys.modules["helion.runtime.kernel"]._find_device
        probes["device"] = (str(find_device(())), isinstance(find_device, Mock))
        if importlib.util.find_spec("cutlass") is not None:
            # With the CuTe DSL, its atoms are probed for the device's target.
            probes["arch"] = mma_support._current_cutlass_arch_name()
        rendered += 1
        if rendered == 3:
            raise RuntimeError(f'File "{head}/pretuned_kernels/tiny/tiny.py", line 3')
        return real_render_launch(*args)

    def launch_dependencies(*args: object) -> list[str]:
        nonlocal resolved
        resolved += 1
        if resolved == 3:
            raise AssertionError(f"no source for a helper of {head}/helion")
        return real_launch_dependencies(*args)

    def to_code(bound: BoundKernel, *args: object, **kwargs: object) -> str:
        # Host code reads the values of the tensors that the environment
        # names: those of this launch, whichever launch made the kernel.
        values = bound.env.runtime_arg_values_by_name
        x, y = built[-1]
        current.append(values == {"x": x, "y": y} and values["x"] is x)
        bound_kernels.append(bound)
        # What the kernel itself refers to, weakly: the tensors it was made
        # with, which are this launch's or those of the launch that made it.
        references = bound._runtime_tensor_refs_by_name
        own.append(references["x"]() is x and references["y"]() is y)
        return real_to_code(bound, *args, **kwargs)  # type: ignore[arg-type]

    real_render_launch = pretuned_codegen.render_launch
    real_launch_dependencies = pretuned_codegen.launch_dependencies
    real_build_arguments = pretuned_codegen.build_arguments
    real_to_code = BoundKernel.to_code
    out = tmp_path / "out"
    out.mkdir()
    # What an earlier run left there is not this run's.
    (out / "0007.py").write_text("stale\n")
    (out / "index.json").write_text("{}\n")
    with (
        _forgetting_modules_of(head),
        # The fake record is a Triton launch, whatever this lane's backend is.
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}),
        patch.object(pretuned_codegen, "render_launch", render_launch),
        patch.object(pretuned_codegen, "launch_dependencies", launch_dependencies),
        patch.object(pretuned_codegen, "build_arguments", build_arguments),
        patch.object(BoundKernel, "to_code", to_code),
    ):
        index = pretuned_codegen.render_kernel(head, record, out)
    assert probes.pop("arch", "sm_100a") == "sm_100a"
    atoms: tuple[str, ...] = ("universal", "warp", "tcgen05")
    if importlib.util.find_spec("cutlass") is not None:
        import cutlass

        # The fbtriton job pins 4.4.2, whose nvgpu module does not
        # export the OperandMajorMode used by the tcgen05 probe.
        if cutlass.__version__ == "4.4.2":
            atoms = ("universal", "warp")
    assert probes == {
        "maxnreg": True,
        "registers": 65536,
        "units": 148,
        "workers": (148, 60, 128),
        "atoms": atoms,
        "device": ("cuda:0", False),
    }
    # Each launch is bound in the mode its benchmark bound it in. The
    # launches and the module's own bind have one binding, and the mode is
    # no part of it: a kernel that was traced in the other mode is bound
    # again (the module's for the first launch, the first launch's for the
    # second), and ``bind`` answers the later launches with the kernel of
    # the second. Each renders with a kernel that was traced in its mode,
    # over its own tensors, whichever launch made the kernel.
    assert inference == [True, False, False, False]
    first, second, fourth, fifth = bound_kernels
    assert first is not second and second is fourth and fourth is fifth
    traced = pretuned_codegen._TRACED_IN_INFERENCE
    assert [traced[kernel] for kernel in bound_kernels] == inference
    assert current == [True, True, True, True]
    assert own == [True, True, False, False]
    assert not torch.is_inference_mode_enabled()
    assert sorted(p.name for p in out.iterdir()) == [
        "0000.py",
        "0001.py",
        "0003.py",
        "0004.py",
        "index.json",
    ]
    assert json.loads((out / "index.json").read_text()) == index
    rows = index["launches"]
    assert [row["id"] for row in rows] == ["0000", "0001", "0002", "0003", "0004"]
    # The same failure reads the same in another checkout.
    assert rows[2]["error"] == (
        'RuntimeError: File "<checkout>/pretuned_kernels/tiny/tiny.py", line 3'
    )
    assert str(head) not in json.dumps(rows[2])
    assert "error" not in rows[0] and "error" not in rows[1]
    # The fourth launch keeps its source: only what it is built over is unknown.
    assert rows[3]["sha256"] == rows[1]["sha256"] and "imports" not in rows[3]
    assert rows[4]["sha256"] == rows[1]["sha256"]
    assert rows[3]["unresolved"] == (
        "AssertionError: no source for a helper of <checkout>/helion"
    )
    assert "error" not in rows[3] and str(head) not in json.dumps(rows[3])
    assert rows[0]["sha256"] != rows[1]["sha256"]
    assert rows[0]["imports"] == sorted(index["modules"])
    assert "helion.runtime" in index["modules"]
    for row, block in zip(rows, (64, 128), strict=False):
        source = (out / f"{row['id']}.py").read_text()
        assert f"_BLOCK_SIZE_0 = tl.constexpr({block})" in source
        assert pretuned_codegen.source_digest(source) == row["sha256"]
        assert "# src[" not in source
    assert index["files"] == record["files"]


def test_compare_fails_when_a_launch_of_a_new_kernel_stops_rendering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The status and the last line of ``compare`` for a kernel that the base
    does not register, from renders that are given here."""
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    base = _fake_checkout(tmp_path / "base", "+", record=False)
    (base / "pretuned_kernels" / "run.py").write_text("KERNELS = []\n")
    path = pretuned_codegen.recorded_kernels(head, "b200")["tiny"]
    record = pretuned_codegen.read_launches(path)
    # When it was recorded, the first launch rendered on CPU what the device
    # compiled, and the second did not render.
    record["launches"][0]["cpu_matches_device"] = True
    record["launches"][1].update(cpu_matches_device=False, cpu_renders=False)
    pretuned_codegen.write_launches(path, record)
    rows = [_row("0000", "a"), _row("0001", None, error="E")]

    def render_tree(
        tree: Path, records: dict[str, Path], out: Path, **options: object
    ) -> dict[str, object]:
        # The base has nothing to render for a kernel that it does not have.
        assert list(records) == ([] if tree == base else ["tiny"])
        return {name: _index(rows) for name in records}

    command = ["compare", "--base-tree", str(base), "--out", str(tmp_path / "out")]
    with (
        patch.object(pretuned_codegen, "REPO_ROOT", head),
        patch.object(pretuned_codegen, "render_tree", render_tree),
    ):
        assert pretuned_codegen.main(command) == 0
        passed = capsys.readouterr().out.splitlines()
        rows[0] = _row("0000", None, error="E")
        assert pretuned_codegen.main(command) == 2
        failed = capsys.readouterr().out.splitlines()
        # A launch that rendered on CPU when it was recorded, if another
        # source than the device compiled, has to render as well.
        rows[0] = _row("0000", "a")
        del record["launches"][1]["cpu_renders"]
        pretuned_codegen.write_launches(path, record)
        assert pretuned_codegen.main(command) == 2
        stopped = capsys.readouterr().out.splitlines()
    assert "    do not render on CPU, as their record says: 1 (0001)" in passed
    assert passed[-1] == (
        "IDENTICAL: 0 of 0 launches of 0 kernels are the same in both "
        "checkouts; new in this checkout: tiny (limited coverage, see notes above)"
    )
    incomplete = (
        "INCOMPLETE: 0 of 0 launches are the same in both checkouts; launches "
        "of a kernel that is new in this checkout do not render: tiny; new in "
        "this checkout: tiny (limited coverage, see notes above)"
    )
    assert "    do not render: 1 (0000)" in failed and failed[-1] == incomplete
    assert "    do not render: 1 (0001)" in stopped and stopped[-1] == incomplete


def test_record_refuses_heuristic_files_from_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``HELION_HEURISTIC_DIR`` set the runtime selects configs from
    there, and a record names the heuristic files beside the kernels."""
    monkeypatch.setenv("HELION_HEURISTIC_DIR", "/elsewhere")
    with pytest.raises(SystemExit, match="unset HELION_HEURISTIC_DIR"):
        pretuned_codegen.main(["record", "--kernels", "softmax"])


def test_record_refuses_a_backend_from_the_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record is of what the nightly benchmark launches, which runs the
    kernels without ``HELION_BACKEND``: under it a kernel whose decorator
    names no backend, such as softmax, is launched on another one."""
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    monkeypatch.setenv("HELION_BACKEND", "cute")
    with pytest.raises(SystemExit, match="unset HELION_BACKEND"):
        pretuned_codegen.main(["record", "--kernels", "softmax"])


def test_gb300_selects_sm103_and_models_the_device(tmp_path: Path) -> None:
    directory = tmp_path / "pretuned_kernels" / "k"
    directory.mkdir(parents=True)
    (directory.parent / "run.py").write_text('KERNELS = ["k"]\n')
    heuristic = directory / "_helion_aot_k_cuda_sm103.py"
    heuristic.touch()
    assert pretuned_codegen.heuristic_files(directory, "k", "gb300") == [heuristic]
    assert not pretuned_codegen.heuristic_files(directory, "k", "b200")
    notes = pretuned_codegen.coverage_notices(tmp_path, "b200", {}, unrecorded=True)
    assert any("outside this b200 comparison: k" in note for note in notes)
    with pretuned_codegen.render_target("gb300"):
        assert config_spec.num_compute_units() == 152
        assert helion.runtime.get_num_sm(torch.device("cuda:0")) == 152
        if importlib.util.find_spec("cutlass") is not None:
            assert mma_support._current_cutlass_arch_name() == "sm_103a"


def test_inputs_are_the_tensors_that_a_bind_on_the_device_makes() -> None:
    """A render traces a kernel's CPU arguments as tensors of the device: with
    the device's dispatch keys, one input for a tensor passed twice, and
    views of one storage still sharing it."""
    dynamic = helion.kernel(_scaled_add.fn, static_shapes=False)
    static = helion.kernel(_scaled_add.fn, static_shapes=True)
    x = torch.zeros(4, 256)
    with (
        patch.dict(os.environ, {"HELION_BACKEND": "triton"}),
        pretuned_codegen.render_target("b200"),
    ):
        bound = dynamic.bind((x, x, 2.0))
        (fake,) = bound.env.input_sources
        views = dynamic.bind((x[:2], x[2:], 2.0))
        first, second = views.env.input_sources
        fresh = static.bind((x, x, 2.0))
        made = list(fresh.env.input_sources)
    for tensor in (fake, first, second, *made):
        assert tensor.device == torch.device("cuda:0")
        assert "AutocastCUDA" in str(torch._C._dispatch_keys(tensor))
    assert first.untyped_storage()._cdata == second.untyped_storage()._cdata
    # A static-shape kernel gets a tensor for every argument, on a device too.
    assert len(made) == 2


def test_notices_name_what_a_comparison_does_not_cover(tmp_path: Path) -> None:
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    path = pretuned_codegen.recorded_kernels(head, "b200")["tiny"]
    records = {"tiny": path}
    notices = pretuned_codegen.coverage_notices
    unlike = (
        "NOTE: tiny: {} of its 2 launches are not known to render on CPU what "
        "the device compiled ({}); for those the comparison sees less"
    )
    # A launch that was never checked against the device is not known to.
    unchecked = unlike.format(2, "2 not checked against the device")
    assert notices(head, "b200", records, unrecorded=True) == [unchecked]
    record = pretuned_codegen.read_launches(path)
    # Nor is one that the device left no source of to compare with, whatever
    # the check says; one that rendered another source is named as that.
    record["launches"][0]["cpu_matches_device"] = False
    record["launches"][1].update(cpu_matches_device=False, device_source="0" * 16)
    pretuned_codegen.write_launches(path, record)
    assert notices(head, "b200", records, unrecorded=True) == [
        unlike.format(
            2,
            "1 not checked against the device, "
            "1 with another source than the device compiled",
        )
    ]
    record["launches"][0]["cpu_matches_device"] = True
    record["launches"][1]["cpu_matches_device"] = True
    pretuned_codegen.write_launches(path, record)
    assert notices(head, "b200", records, unrecorded=True) == []
    # One launch unlike the device, a function that was not recorded, a file
    # that changed since; a kernel without a record, and one that is pretuned
    # only for hardware that has no CPU model.
    record["launches"][1].update(cpu_matches_device=False, cpu_renders=False)
    record["skipped"] = [{"function": "f", "reason": "r"}]
    pretuned_codegen.write_launches(path, record)
    (head / "pretuned_kernels" / "tiny" / "tiny.py").write_text("# edited\n")
    (head / "pretuned_kernels" / "run.py").write_text(
        'KERNELS = [\n    "tiny",\n    "other",\n    "older",\n]\n'
    )
    for name, compute in (("other", "cuda_sm100"), ("older", "cuda_sm90")):
        directory = head / "pretuned_kernels" / name
        directory.mkdir()
        (directory / f"_helion_aot_{name}_{compute}.py").write_text("# heuristic\n")
    partial = (
        "NOTE: tiny: the record does not hold every launch of the benchmark; see "
        "pretuned_kernels/tiny/tiny.launches.b200.json"
    )
    stale = (
        "NOTE: files changed after the launches were recorded; record again on "
        "a b200: tiny"
    )
    covered = [unlike.format(1, "1 without a CPU render"), partial, stale]
    assert notices(head, "b200", records, unrecorded=True) == [
        *covered,
        "NOTE: no b200 launch record, so not compared: other",
        "NOTE: pretuned only for hardware without a CPU model, so not compared: older",
    ]
    # With kernels named on the command line, only theirs.
    assert notices(head, "b200", records, unrecorded=False) == covered


def test_record_tracks_edits_and_additions_to_binding_tables(tmp_path: Path) -> None:
    tree = _fake_checkout(tmp_path / "tree", "+", record=True)
    tables = tree / "pretuned_kernels/tiny/bindings"
    tables.mkdir()
    first = tables / "first.json"
    first.write_text("[]")
    path = pretuned_codegen.recorded_kernels(tree, "b200")["tiny"]
    record = pretuned_codegen.read_launches(path)
    files = pretuned_codegen.benchmark_files(tree, "tiny", record["launches"], "b200")
    record["files"] = pretuned_codegen.file_digests(tree, files)
    assert not pretuned_codegen.out_of_date(tree, record)
    first.write_text("[1]")
    assert pretuned_codegen.out_of_date(tree, record)
    first.write_text("[]")
    assert not pretuned_codegen.out_of_date(tree, record)
    (tables / "second.json").write_text("[]")
    assert pretuned_codegen.out_of_date(tree, record)


def test_missing_records_are_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = _fake_checkout(tmp_path / "tree", "+", record=False)
    with patch.object(pretuned_codegen, "REPO_ROOT", tree):
        assert pretuned_codegen.main(["compare"]) == 2
        lines = capsys.readouterr().out.splitlines()
        assert any("no b200 launch record" in line and "tiny" in line for line in lines)
        assert lines[-1].startswith("INCOMPLETE:")
        assert pretuned_codegen.main(["compare", "--kernels", "tiny"]) == 2
        assert "INCOMPLETE: no launch record for: tiny" in capsys.readouterr().out


def test_aot_heuristic_loads_on_the_modelled_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    monkeypatch.delenv("HELION_AOT_MODE", raising=False)
    monkeypatch.setenv("HELION_BACKEND", "triton")
    with (
        patch.dict(aot_cache._heuristic_file_cache, clear=True),
        pretuned_codegen.render_target("b200"),
    ):
        runner = pretuned_codegen._load_runner(REPO_ROOT)
        name = pretuned_codegen.registered_module("softmax")
        with patch.dict(sys.modules):
            module = runner._import_kernel_module("softmax")
            module.softmax.bind((torch.zeros(32, 512),))
            key = module.softmax._key_fn
            assert key.heuristic_file.name == "_helion_aot_softmax_cuda_sm100.py"
            assert sys.modules[name] is module


@onlyBackends(["cute"])
def test_aot_policy_uses_the_modelled_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    monkeypatch.delenv("HELION_AOT_MODE", raising=False)
    with (
        patch.dict(aot_cache._heuristic_file_cache, clear=True),
        pretuned_codegen.render_target("b200"),
    ):
        # Policy-specific AOT key loading consults the device even when no
        # matching file exists. A real lookup in a CPU process would fail.
        policy = helion.CuteStructuralPolicy()
        kernel = helion.aot_kernel(
            _scaled_add.fn, backend="cute", cute_structural_policy=policy
        )
        bound = kernel.bind((torch.zeros(8), torch.ones(8), 2.0))
        assert bound.kernel.cute_structural_policy == policy


def test_matching_render_errors_alone_are_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = _fake_checkout(tmp_path / "tree", "+", record=True)
    rows = [_row(key, None, error="unsupported") for key in ("0000", "0001")]
    command = ["compare", "--base-tree", str(tree), "--out", str(tmp_path / "out")]
    with (
        patch.object(pretuned_codegen, "REPO_ROOT", tree),
        patch.object(
            pretuned_codegen, "render_tree", return_value={"tiny": _index(rows)}
        ),
    ):
        assert pretuned_codegen.main(command) == 2
        assert "INCOMPLETE: no launch rendered on CPU" in capsys.readouterr().out
        rows[0] = _row("0000", "a")
        assert pretuned_codegen.main(command) == 0
        verdict = capsys.readouterr().out.splitlines()[-1]
        assert verdict.startswith("IDENTICAL: 1 of 2")
        assert "limited coverage" in verdict


def test_the_base_is_the_commit_of_main_that_a_checkout_is_based_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "-q", "origin/main"],
        check=False,
        capture_output=True,
    )
    if result.returncode == 0:
        base = pretuned_codegen._merge_base(REPO_ROOT)
        assert len(base) == 40 and int(base, 16) >= 0
    # Outside a repository there is none: the base has to be named.
    with pytest.raises(SystemExit, match="--base or --base-tree"):
        pretuned_codegen._merge_base(tmp_path)


def test_the_base_is_checked_out_from_the_repository_it_was_found_in(
    tmp_path: Path,
) -> None:
    """``compare --tree`` names another checkout, which may be another
    clone: its base is a commit of that repository."""
    repository = tmp_path / "clone"
    repository.mkdir()
    git = ["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repository / "marker.txt").write_text("base\n")
    subprocess.run([*git, "add", "marker.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
    (repository / "marker.txt").write_text("edited\n")
    args = SimpleNamespace(base_tree=None, base="HEAD")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pretuned_codegen.base_checkout(args, scratch, repository) as base:
        assert base == scratch / "base"
        assert (base / "marker.txt").read_text() == "base\n"
    assert not (scratch / "base").exists()
    # An existing checkout is used as it is.
    args = SimpleNamespace(base_tree=str(repository), base=None)
    with pretuned_codegen.base_checkout(args, scratch, tmp_path) as base:
        assert base == repository and (base / "marker.txt").read_text() == "edited\n"


@pytest.mark.slow
def test_compare_renders_two_checkouts_and_finds_the_same_source(
    tmp_path: Path,
) -> None:
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    base = _fake_checkout(tmp_path / "base", "+", record=False)
    result = _compare(head, base, tmp_path / "out")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == (
        "IDENTICAL: 2 of 2 launches of 1 kernels are the same in both checkouts (limited coverage, see notes above)"
    )
    for side in ("base", "head"):
        index = json.loads(
            (tmp_path / "out" / side / "tiny" / "index.json").read_text()
        )
        assert [row["id"] for row in index["launches"]] == ["0000", "0001"]
        assert all(len(row["sha256"]) == 64 for row in index["launches"])
        assert "helion.runtime" in index["modules"]
        source = (tmp_path / "out" / side / "tiny" / "0000.py").read_text()
        assert "_BLOCK_SIZE_0 = tl.constexpr(64)" in source


@pytest.mark.slow
def test_compare_reports_the_launches_whose_source_differs(tmp_path: Path) -> None:
    # The records are those of the checkout whose script runs; --tree names
    # another checkout to render them in.
    records = _fake_checkout(tmp_path / "records", "+", record=True)
    head = _fake_checkout(tmp_path / "head", "-", record=False)
    base = _fake_checkout(tmp_path / "base", "+", record=False)
    result = _compare(records, base, tmp_path / "out", "--tree", str(head))
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"this checkout: {head}" in result.stdout
    assert "the benchmark's own files differ between the checkouts" in result.stdout
    assert "files changed after the launches were recorded" in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "DIFFERENT: 0 of 2 launches are the same in both checkouts; "
        "1 of 1 kernels differ: tiny (limited coverage, see notes above)"
    )
    # Both launches change in the same way: one group, with a diff each.
    assert result.stdout.count("differ, change ") == 1
    diff = (tmp_path / "out" / "diffs" / "tiny" / "0001.diff").read_text()
    assert any(line.startswith("-") and " + " in line for line in diff.splitlines())
    assert any(line.startswith("+") and " - " in line for line in diff.splitlines())
    assert (tmp_path / "out" / "report.txt").read_text() in result.stdout


@pytest.mark.slow
def test_compare_is_incomplete_when_a_checkout_does_not_render_a_kernel(
    tmp_path: Path,
) -> None:
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    base = _fake_checkout(tmp_path / "base", "+", record=False)
    (base / "pretuned_kernels" / "tiny" / "tiny.py").unlink()
    # A relative --out is relative to where the command runs.
    command = [sys.executable, str(head / "scripts" / SCRIPT.name), "compare"]
    command += ["--base-tree", str(base), "--out", "result", "--jobs", "1"]
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, cwd=tmp_path
    )
    # Neither the same nor different: the status of a comparison that failed.
    assert result.returncode == 2, result.stdout + result.stderr
    assert "    base did not render: " in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "INCOMPLETE: 0 of 2 launches are the same in both checkouts; "
        "1 of 1 kernels were not rendered: tiny (limited coverage, see notes above)"
    )
    assert f"sources, diffs and logs: {tmp_path / 'result'}" in result.stdout
    assert (tmp_path / "result" / "head" / "tiny" / "0001.py").is_file()


@pytest.mark.slow
def test_compare_names_a_kernel_that_the_base_does_not_register(
    tmp_path: Path,
) -> None:
    """A kernel published in the compared checkout: the base has nothing to
    render for it, which is no failure of the comparison."""
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    base = _fake_checkout(tmp_path / "base", "+", record=False)
    (base / "pretuned_kernels" / "run.py").write_text("KERNELS = [\n]\n")
    (base / "pretuned_kernels" / "tiny" / "tiny.py").unlink()
    result = _compare(head, base, tmp_path / "out")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "    new in this checkout, the base has no such kernel: 2 of 2 launches render"
    ) in result.stdout.splitlines()
    assert result.stdout.splitlines()[-1] == (
        "IDENTICAL: 0 of 0 launches of 0 kernels are the same in both checkouts; "
        "new in this checkout: tiny (limited coverage, see notes above)"
    )
    assert not (tmp_path / "out" / "base" / "tiny").exists()


@pytest.mark.parametrize(
    ("message", "expected"),
    [("last words\n  \n", "last words"), (" \n\n", "exit status 3")],
)
def test_renderer_uses_log_for_an_interrupted_worker(
    tmp_path: Path, message: str, expected: str
) -> None:
    out = tmp_path / "out"
    target = out / "tiny"
    target.mkdir(parents=True)
    error = target / "error.txt"
    error.write_text("an earlier failure")

    def interrupted(
        *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert not error.exists()
        error.touch()
        (target / "render.log").write_text(message)
        return subprocess.CompletedProcess(["worker"], 3)

    with patch.object(subprocess, "run", interrupted):
        results = pretuned_codegen.render_tree(
            tmp_path,
            {"tiny": tmp_path / "record.json"},
            out,
            jobs=1,
            python=sys.executable,
            announce=lambda _: None,
        )
    assert results["tiny"]["error"] == expected


@pytest.mark.slow
def test_a_new_record_notes_which_launches_the_cpu_model_reproduces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    head = _fake_checkout(tmp_path / "head", "+", record=True)
    spec = importlib.util.spec_from_file_location(
        "_pretuned_codegen_copy", head / "scripts" / SCRIPT.name
    )
    assert spec is not None and spec.loader is not None
    copy = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"_pretuned_codegen_copy": copy}):
        spec.loader.exec_module(copy)
    assert head == copy.REPO_ROOT
    path = copy.recorded_kernels(head, "b200")["tiny"]
    # A relative --out is relative to where the command runs.
    monkeypatch.chdir(tmp_path)
    assert copy.main(["render", "--out", "rendered", "--jobs", "1"]) == 0
    index = json.loads((tmp_path / "rendered" / "tiny" / "index.json").read_text())
    digests = [row["sha256"] for row in index["launches"]]
    assert len(set(digests)) == 2
    # What the device compiled: the CPU's source for the first launch, another
    # source for the second, and none recorded for a third. A fourth launch
    # has a config that the CPU does not render.
    record = copy.read_launches(path)
    record["launches"].append(dict(record["launches"][0], config=1))
    record["configs"].append({"block_sizes": [3]})
    record["launches"].append(
        dict(record["launches"][0], config=2, cpu_matches_device=True)
    )
    record["launches"][0]["device_source"] = digests[0][:16]
    record["launches"][1]["device_source"] = digests[0][:16]
    # A note from an earlier check, when the launch did not render.
    record["launches"][0]["cpu_renders"] = False
    copy.write_launches(path, record)
    assert copy.confirm_on_cpu(path) is None
    confirmed = copy.read_launches(path)["launches"]
    assert [launch["cpu_matches_device"] for launch in confirmed] == [
        True,
        False,
        False,
        False,
    ]
    # Only the launch without a render says that it has none.
    assert [launch.get("cpu_renders") for launch in confirmed] == [
        None,
        None,
        None,
        False,
    ]
    # The digests stay: the record can be confirmed again in this checkout.
    assert [launch.get("device_source") for launch in confirmed] == [
        digests[0][:16],
        digests[0][:16],
        None,
        None,
    ]
    # A record that does not render stays as it was, and the command fails.
    (head / "pretuned_kernels" / "tiny" / "tiny.py").write_text(
        # Native modules can print diagnostics after the traceback at exit.
        "import atexit\n"
        "atexit.register(print, 'unrelated shutdown message')\n"
        "raise ImportError('no kernel here: ' + chr(0xdcff))\n"
    )
    before = path.read_bytes()
    capsys.readouterr()
    assert copy.main(["confirm", "--kernels", "tiny", "--jobs", "1"]) == 2
    assert capsys.readouterr().out == (
        "tiny: not checked, its record is as it was: ImportError: no kernel here: \\udcff\n"
    )
    assert path.read_bytes() == before
