from __future__ import annotations

import ast
from collections import namedtuple
import contextlib
import functools
import itertools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import NamedTuple

import pytest
import sympy
import torch
from torch._inductor import ir
from torch._inductor import select_algorithm
from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

import helion
from helion import _compat
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.triton_codegen import use_triton_cpu_interpreter
import helion.language as hl
from helion.runtime.kernel import BoundKernel

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


class _Widths(NamedTuple):
    n: int


_RenamedWidths = namedtuple("Widths", ["class"], rename=True)  # noqa: PYI024


def _option_width(kind, n):
    # The kernel language resolves field access. A Python host helper
    # can also call properties and methods of the original class.
    return kind(n).width


@pytest.fixture(autouse=True)
def clear_version_caches():
    def clear():
        _compat.requires_torch_version.cache_clear()
        _compat.torch_uses_template_producer_fusion.cache_clear()
        _compat.supports_torch_compile_template_lowering.cache_clear()
        _compat.supports_torch_compile_fusion.cache_clear()

    clear()
    yield
    clear()


@pytest.mark.parametrize(
    "torch_version,producer_api",
    [
        ("2.13.0", False),
        ("2.15.1+cu130", False),
        ("2.16.0.dev20261005", False),
        ("2.16.0.dev20261006+cu130", False),
        ("2.16.0.dev20261007+cu130", True),
        ("2.16.0.dev20261008", True),
        ("2.16.0a0+gitabcdef", True),
        ("2.16.0rc1", True),
        ("2.16.0", True),
        ("2.17.0.dev20261008", True),
    ],
)
def test_template_fusion_version_boundary(monkeypatch, torch_version, producer_api):
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(ir, "TemplateBuffer", _ProducerTemplate)
    assert _compat.torch_uses_template_producer_fusion() is producer_api


@onlyBackends(["triton"])
@skipIfRefEager("requires Helion kernel capture")
def test_named_tuple_constant_survives_capture_and_wrapper_loading(monkeypatch) -> None:
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("requires Helion kernel capture")
    from torch._dynamo.backends.registry import lookup_backend
    from torch._inductor.codecache import PyCodeCache

    from helion._compiler._dynamo.higher_order_ops import plain_constant_args
    from helion._compiler._inductor.template_buffer import _constant_repr

    class Cols(NamedTuple):
        n: int

        @property
        def width(self) -> int:
            return self.n * 2

    class Options(NamedTuple):
        cols: Cols
        offsets: list[int]

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def add(x, spec):
        assert x.numel() == _option_width(type(spec.cols), spec.cols.n)
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            out[t] = x[t] + spec.offsets[0]
        return out

    def call(x):
        return add(x, Options(Cols(2), [7]))

    records = []

    def capture(gm, args):
        for node in gm.graph.nodes:
            assert node.target not in (Cols, Options)
            if "constant_args" in node.kwargs:
                records.append(
                    plain_constant_args(node.kwargs["constant_args"])["spec"]
                )
        return lookup_backend("aot_eager")(gm, args)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(4.0)
        result = torch.compile(call, backend=capture, fullgraph=True)(x)
        torch.testing.assert_close(result, x + 7)
    (spec,) = records
    assert type(spec) is Options
    assert type(spec.cols) is Cols
    definitions = []
    value = _constant_repr(spec, definitions)
    wrapper = PyCodeCache.load("\n".join([*definitions, f"def make(): return {value}"]))
    rebuilt = wrapper.make()
    assert type(rebuilt) is Options
    assert type(rebuilt.cols) is Cols
    assert rebuilt.cols.width == 4
    assert rebuilt.offsets == [7]
    rebuilt.offsets.append(8)
    assert wrapper.make().offsets == [7]

    renamed = namedtuple("Renamed", ["class"], rename=True)  # noqa: PYI024
    definitions = []
    value = _constant_repr((_RenamedWidths(5), renamed(6)), definitions)
    wrapper = PyCodeCache.load("\n".join([*definitions, f"def make(): return {value}"]))
    widths, special = wrapper.make()
    assert type(widths) is _RenamedWidths
    assert widths._0 == 5
    assert type(special) is renamed
    assert special._0 == 6


@onlyBackends(["triton"])
@skipIfRefEager("requires Helion kernel capture")
def test_wrapper_distinguishes_same_named_local_classes(monkeypatch) -> None:
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("requires Helion kernel capture")
    from torch._inductor.codecache import PyCodeCache

    from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table
    from helion._compiler._inductor.template_buffer import _constant_repr
    from helion._compiler._inductor.template_buffer import render_inductor_ast
    from helion._compiler._inductor.template_buffer import unparse

    def make_options(factor):
        class Options(NamedTuple):
            n: int

            @property
            def width(self) -> int:
                return self.n * factor

        return Options(2)

    first, second = make_options(2), make_options(3)
    assert type(first).__qualname__ == type(second).__qualname__

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def add(x, spec=first):
        width = _option_width(type(spec), spec.n)
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            out[t] = x[t] + width
        return out

    def call(x):
        return add(x), add(x, second)

    use_triton_cpu_interpreter(monkeypatch)
    keys = []
    with cpu_render_target():
        x = torch.arange(4.0)
        got = torch.compile(call, backend="aot_eager", fullgraph=True)(x)
        torch.testing.assert_close(got, (x + first.width, x + second.width))
        for spec in (first, second, first):
            arguments = {"spec": spec}
            helion_kernel_side_table.pack_constants(arguments)
            keys.append(arguments["spec.record_spec"])
            bound = add.bind((x, spec))
            root = render_inductor_ast(
                bound, bound.config_spec.default_config(), symbolic_input_layouts=False
            )
            source = unparse(root, output_origin_lines=False)
            definitions = []
            value = _constant_repr(spec, definitions)
            module = PyCodeCache.load(
                "\n".join([source, *definitions, f"def make(): return {value}"])
            )
            assert type(module.make()) is type(spec)
            torch.testing.assert_close(module.add(x, module.make()), x + spec.width)
    assert keys[0] != keys[1]
    assert keys[0] == keys[2]


@onlyBackends(["triton"])
@skipIfRefEager("requires Helion kernel capture")
def test_named_tuple_constant_host_type_check(monkeypatch) -> None:
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("requires Helion kernel capture")

    from torch._inductor.codecache import PyCodeCache

    from helion._compiler._inductor.template_buffer import _constant_repr
    from helion._compiler._inductor.template_buffer import render_inductor_ast
    from helion._compiler._inductor.template_buffer import unparse

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def add(x, spec):
        assert type(spec) is _Widths
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            out[t] = x[t] + spec.n
        return out

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(4.0)
        spec = _Widths(7)
        bound = add.bind((x, spec))
        root = render_inductor_ast(
            bound, bound.config_spec.default_config(), symbolic_input_layouts=False
        )
        source = unparse(root, output_origin_lines=False)
        definitions = []
        value = _constant_repr(spec, definitions)
        module = PyCodeCache.load(
            "\n".join([source, *definitions, f"def call(x): return add(x, {value})"])
        )
        result = module.call(x)
        torch.testing.assert_close(result, x + 7)


@pytest.mark.parametrize("unique_names", [False, True])
def test_inline_templates_keep_unique_wrapper_names(
    monkeypatch: pytest.MonkeyPatch, unique_names: bool
) -> None:
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("this PyTorch build lacks Helion template fusion entrypoints")
    from torch._inductor import config as inductor_config
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.codegen.triton import TritonScheduling
    from torch._inductor.sizevars import SizeVarAllocator
    from torch._inductor.utils import IndentedBuffer

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
    from helion._compiler._inductor.template_buffer import _HelionInductorKernel

    # Exercise Helion's real placeholder renamer with Inductor's two substitution
    # paths without a GPU.
    backend = SimpleNamespace(
        device_code_in_strings=False,
        scope_inductor_kernel_globals=lambda *args: None,
    )

    def render_body(_self: object, i: int) -> str:
        root = ast.parse(
            f"_BLOCK_SIZE_0 = {i}\n"
            f"def _helion_k(): return _BLOCK_SIZE_0, 'triton_'\n"
            f"def k(): return _helion_k()\n"
            f"k.launch_count = {i}\n"
        )
        template = HelionTemplateBuffer.__new__(HelionTemplateBuffer)
        template._helion_kernel = SimpleNamespace(name="k")  # type: ignore[assignment]
        template._bound_kernel = SimpleNamespace(  # type: ignore[assignment]
            env=SimpleNamespace(backend=backend)
        )
        template._rename_with_placeholders(root)
        return ast.unparse(root)

    monkeypatch.setattr(
        select_algorithm.ExternalTritonTemplateKernel,
        "codegen_template_body",
        render_body,
    )
    header = IndentedBuffer()
    suffixes = itertools.count()
    wrapper = SimpleNamespace(
        src_to_kernel={},
        header=header,
        comment="#",
        next_kernel_suffix=lambda: str(next(suffixes)),
        add_import_once=lambda _: None,
    )
    scheduler = object.__new__(TritonScheduling)
    calls: list[str] = []
    template_buf = SimpleNamespace(
        get_size=lambda: [1],
        get_layout=lambda: SimpleNamespace(
            device=torch.device("cpu"), dtype=torch.float32, size=[1], stride=[1]
        ),
        get_name=lambda: "buf0",
        allowed_prologue_inps=OrderedSet(),
        load_input_fusion_allowed_inputs=OrderedSet(),
    )
    with (
        V.set_graph_handler(
            SimpleNamespace(
                wrapper_code=wrapper,
                sizevars=SizeVarAllocator(),
                device_ops=SimpleNamespace(),
            )
        ),
        inductor_config.patch(
            {
                "triton.descriptive_names": False,
                "triton.unique_kernel_names": unique_names,
            }
        ),
    ):
        for i in (1, 2):
            kernel = _HelionInductorKernel(template_buf)  # type: ignore[arg-type]
            src = kernel.codegen_template_body(i)
            assert kernel.estimate_kernel_num_bytes() == 0
            assert kernel.imports_for_benchmark_kernel() == ""
            bench = kernel.codegen_kernel_benchmark(None).getvalue()
            assert bench == ""
            calls.append(
                scheduler.define_kernel(f"# prefix\n{src}\n{bench}# suffix", [], kernel)
            )
        standalone = SIMDScheduling.generate_kernel_code_from_nodes(
            SimpleNamespace(codegen_template=lambda *args, **kwargs: src),
            [
                SimpleNamespace(
                    is_template=lambda: True,
                    get_prologue_template_epilogue=lambda _: ([], None, []),
                )
            ],
            benchmark_kernel=True,
        )
    assert standalone.startswith("_BLOCK_SIZE_0_triton_ = 2\n")
    assert "def triton_():" in standalone
    code = header.getvalue()
    assert code.count("# prefix") == code.count("# suffix") == 2
    module = PyCodeCache.load(code)
    assert [getattr(module, call).launch_count for call in calls] == [1, 2]
    assert [getattr(module, call)() for call in calls] == [
        (1, "triton_"),
        (2, "triton_"),
    ]


def test_benchmark_fusion_disables_prologue_fusion(
    monkeypatch: pytest.MonkeyPatch, template_api: tuple[str, type, str]
) -> None:
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("this PyTorch build lacks Helion template fusion entrypoints")
    from torch._inductor import config as inductor_config

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    torch_version, template_cls, hook = template_api
    monkeypatch.setattr(torch, "__version__", torch_version)
    _compat.torch_uses_template_producer_fusion.cache_clear()
    monkeypatch.setattr(ir.TemplateBuffer, "__init__", template_cls.__init__)
    monkeypatch.setattr(
        ir.TemplateBuffer, hook, getattr(template_cls, hook), raising=False
    )
    monkeypatch.setattr(
        ir.TemplateBuffer,
        "get_allowed_prologue_inps",
        _LegacyTemplate.get_allowed_prologue_inps,
        raising=False,
    )
    with inductor_config.patch(benchmark_fusion=True):
        template = HelionTemplateBuffer(
            layout=None,  # type: ignore[arg-type]
            inputs=[],
            kernel=None,  # type: ignore[arg-type]
            bound_kernel=None,  # type: ignore[arg-type]
            constant_args={},
            allowed_prologue_inps=OrderedSet(("producer",)),
        )
    assert template.allow_prologue_fusion is False
    assert template.get_allowed_prologue_inps() == OrderedSet()


class _LegacyTemplate:
    def __init__(
        self,
        layout,
        inputs,
        make_kernel_render,
        mutated_inputs=None,
        allowed_prologue_inps=None,
        named_inputs=None,
    ):
        self.inputs = inputs
        self.allowed_prologue_inps = allowed_prologue_inps or OrderedSet()
        self.allow_prologue_fusion = None
        self.allow_epilogue_fusion = None

    def get_allowed_prologue_inps(self):
        return self.allowed_prologue_inps

    def has_aliasing_or_mutation_for_prologue_fusion(self, node):
        return node.has_aliasing_or_mutation()


class _ProducerTemplate:
    def __init__(
        self,
        layout,
        inputs,
        make_kernel_render,
        mutated_inputs=None,
        load_input_fusion_allowed_inputs=None,
        store_output_fusion_allowed_inputs=None,
        named_inputs=None,
    ):
        self.inputs = inputs
        self.load_input_fusion_allowed_inputs = (
            load_input_fusion_allowed_inputs or OrderedSet()
        )
        self.store_output_fusion_allowed_inputs = (
            store_output_fusion_allowed_inputs or OrderedSet()
        )
        self.allow_prologue_fusion = None
        self.allow_epilogue_fusion = None

    def has_aliasing_or_mutation_for_producer_fusion(self, node):
        return node.has_aliasing_or_mutation()


@pytest.mark.parametrize(
    "missing_api", ["template_class", "constructor_keyword", "mutation_hook"]
)
def test_template_fusion_requires_the_new_api(monkeypatch, missing_api):
    monkeypatch.setattr(torch, "__version__", "2.16.0.dev20261007+cu130")
    monkeypatch.setattr(ir, "TemplateBuffer", _ProducerTemplate)
    if missing_api == "template_class":
        monkeypatch.delattr(ir, "TemplateBuffer")
    elif missing_api == "constructor_keyword":
        monkeypatch.setattr(_ProducerTemplate, "__init__", _LegacyTemplate.__init__)
    else:
        monkeypatch.delattr(
            _ProducerTemplate, "has_aliasing_or_mutation_for_producer_fusion"
        )
    assert not _compat.torch_uses_template_producer_fusion()


@pytest.fixture(params=["legacy", "producer", "new-version-legacy"])
def template_api(request):
    if request.param == "producer":
        return (
            "2.16.0.dev20261007+cu130",
            _ProducerTemplate,
            "has_aliasing_or_mutation_for_producer_fusion",
        )
    return (
        "2.16.0a0+gitabcdef"
        if request.param == "new-version-legacy"
        else "2.16.0.dev20261006+cu130",
        _LegacyTemplate,
        "has_aliasing_or_mutation_for_prologue_fusion",
    )


@pytest.mark.parametrize("matching_version", [True, False])
def test_fusion_support_checks_the_versioned_hook(
    monkeypatch, template_api, matching_version
):
    torch_version, template_cls, hook = template_api
    if not matching_version:
        torch_version = (
            "2.16.0.dev20261006"
            if template_cls is _ProducerTemplate
            else "2.16.0.dev20261007"
        )
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(ir, "TemplateBuffer", template_cls)
    monkeypatch.setattr(
        select_algorithm, "ExternalTritonTemplateKernel", object, raising=False
    )
    # A new version that still exposes the legacy API should remain supported.
    assert _compat.supports_torch_compile_fusion() is (
        matching_version or template_cls is _LegacyTemplate
    )


@pytest.mark.parametrize("allowed", [None, OrderedSet(("producer",))])
def test_template_adapter_preserves_inputs_and_mutation_gate(
    monkeypatch, template_api, allowed
):
    if not _compat.supports_torch_compile_fusion():
        pytest.skip("this PyTorch build lacks Helion template fusion entrypoints")
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    torch_version, template_cls, hook = template_api
    monkeypatch.setattr(torch, "__version__", torch_version)
    _compat.torch_uses_template_producer_fusion.cache_clear()
    monkeypatch.setattr(ir.TemplateBuffer, "__init__", template_cls.__init__)
    monkeypatch.setattr(
        ir.TemplateBuffer, hook, getattr(template_cls, hook), raising=False
    )
    monkeypatch.setattr(
        ir.TemplateBuffer,
        "get_allowed_prologue_inps",
        _LegacyTemplate.get_allowed_prologue_inps,
        raising=False,
    )
    allowed = allowed.copy() if allowed is not None else None
    template = HelionTemplateBuffer(
        layout=None,
        inputs=[],
        kernel=None,
        bound_kernel=None,
        constant_args={},
        allowed_prologue_inps=allowed,
    )
    actual = template.get_allowed_prologue_inps()
    assert actual == (allowed or OrderedSet())
    if allowed:
        assert actual is allowed
    if template_cls is _ProducerTemplate:
        assert not template.store_output_fusion_allowed_inputs

    # Use the scheduler's actual entrypoint for each API. The conservative
    # base-class hook would reject even independent synthetic mutations.
    gate = getattr(template, hook)
    mutation = SimpleNamespace(
        node=object.__new__(ir.MutationOutput),
        get_aliases=lambda: (),
        get_mutations=lambda: ("mutated",),
    )
    node = SimpleNamespace(
        get_outputs=lambda: [mutation],
        has_aliasing_or_mutation=lambda: True,
    )
    assert gate(node) is False
    actual.add("mutated")
    assert gate(node) is True


@helion.kernel(autotune_effort="none")
def _reads_identity_and_device_metadata(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    assert x is not None
    out = torch.empty(y.size())
    for tile_m, tile_n in hl.tile(y.size()):
        loaded = hl.load(y, [tile_m, tile_n])
        out[tile_m, tile_n] = x[tile_m, tile_n].to(x.dtype) + loaded
    return out


@helion.kernel(autotune_effort="none")
def _reads_layout_and_grid_bounds(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def _reads_values(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for tile in hl.tile(out.size()):
        out[tile] = out[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def _reads_identity_and_no_load(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x is not y
    out = torch.empty_like(y)
    for tile in hl.tile(x.size()):
        out[tile] = y[tile] * 2
    return out


@helion.kernel(autotune_effort="none")
def _reads_types(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert isinstance(x, torch.Tensor)
    assert not isinstance(y, torch.nn.Parameter)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def _reads_loads_in_two_loops(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile_m in hl.tile(y.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(y.size(1)):
            acc = acc + x[tile_m, tile_n].sum(-1)
        for tile_n in hl.tile(y.size(1)):
            same = hl.load(y, [tile_m, tile_n]) + y[tile_m, tile_n]
            out[tile_m, tile_n] = x[tile_m, tile_n] - acc[:, None] + same
    return out


@helion.kernel(autotune_effort="none")
def _reads_loads_in_two_branches(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    for tile_m, tile_n in hl.tile(y.size()):
        if tile_m.begin == 0:
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
        else:
            out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return out


@helion.kernel(autotune_effort="none")
def _reads_nested_reloads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # x[tile] again in a branch inside its first load's block, and inside an
    # inner loop: one form, as the inner loads reuse the outer one.
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        if tile.begin == 0:
            a = a + x[tile]
        for _ in hl.tile(y.size(1)):
            a = a + x[tile]
        out[tile] = a
    return out


@helion.kernel(autotune_effort="none")
def _reads_unrolled_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # x[tile_m, i] is a load per unrolled iteration, each at another column;
    # y[tile_m, 0] is one load whatever the iteration.
    out = x.new_zeros([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for i in hl.static_range(1, 3):
            acc = acc + x[tile_m, i] + y[tile_m, 0]
        out[tile_m] = acc
    return out


@helion.kernel(autotune_effort="none")
def _reads_tuple_loop_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A loop over a tuple unrolls by repeating its body: x[tile_m, c] is a
    # load per element.
    out = x.new_zeros([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for c in (1, 2):
            acc = acc + x[tile_m, c]
        out[tile_m] = acc
    return out


@helion.kernel(autotune_effort="none")
def _reads_named_tuple_loop_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A loop over a tuple named by a variable unrolls in the device IR, past
    # the AST the analysis reads: x[tile_m, c] is still a load per element.
    out = x.new_zeros([x.size(0)])
    cols = (1, 2)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for c in cols:
            acc = acc + x[tile_m, c]
        out[tile_m] = acc
    return out


@helion.kernel(autotune_effort="none")
def _reads_comprehension_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # A comprehension unrolls in the device IR too.
    out = x.new_zeros([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        parts = [x[tile_m, c] for c in (1, 2)]
        out[tile_m] = parts[0] + parts[1]
    return out


@helion.kernel(autotune_effort="none")
def _reads_derived_unrolled_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # An index computed from an hl.static_range variable: a load per
    # iteration as well.
    out = x.new_zeros([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for i in hl.static_range(1, 3):
            j = i + 1
            acc = acc + x[tile_m, j]
        out[tile_m] = acc
    return out


@helion.kernel(autotune_effort="none")
def _reads_masked_loads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile_m, tile_n in hl.tile(y.size()):
        mask = (tile_n.index % 2 == 0)[None, :]
        even = hl.load(y, [tile_m, tile_n], extra_mask=mask)
        mask = (tile_n.index % 2 == 1)[None, :]
        odd = hl.load(y, [tile_m, tile_n], extra_mask=mask)
        out[tile_m, tile_n] = even + odd + hl.load(x, [tile_m, tile_n], extra_mask=mask)
    return out


@helion.kernel(autotune_effort="none", static_shapes=False)
def _reads_dynamic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = x.new_empty(x.shape)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


# Kernels on one axis, each a distinct way the generated code reads a
# parameter; each binds on CPU in well under a second.
@pytest.mark.parametrize(
    "kernel,expected",
    [
        (
            _reads_identity_and_device_metadata,
            {"x": {"referenced", "device"}, "y": {"size"}},
        ),
        (
            _reads_layout_and_grid_bounds,
            {"x": {"device"}, "y": {"size", "stride", "dtype", "device"}},
        ),
        (_reads_values, {"x": {"values", "device", "referenced"}}),
        (
            _reads_identity_and_no_load,
            {
                "x": {"values", "device", "referenced"},
                "y": {"values", "size", "stride", "dtype", "device"},
            },
        ),
        (
            _reads_types,
            {"x": {"size", "stride", "dtype", "device", "referenced"}, "y": {"values"}},
        ),
        (
            _reads_loads_in_two_loops,
            {"x": {"values", "device"}, "y": {"size", "stride", "dtype", "device"}},
        ),
        (
            _reads_loads_in_two_branches,
            {"x": {"values", "device"}, "y": {"size", "stride", "dtype", "device"}},
        ),
        (
            _reads_nested_reloads,
            {"x": {"size", "stride", "dtype", "device"}, "y": {"referenced"}},
        ),
        (
            _reads_unrolled_loads,
            {"x": {"values", "size", "dtype", "device"}},
        ),
        (
            _reads_tuple_loop_loads,
            {"x": {"values", "size", "dtype", "device"}, "y": {"referenced"}},
        ),
        (
            _reads_derived_unrolled_loads,
            {"x": {"values", "size", "dtype", "device"}, "y": {"referenced"}},
        ),
        (
            _reads_named_tuple_loop_loads,
            {"x": {"values", "size", "dtype", "device"}, "y": {"referenced"}},
        ),
        (
            _reads_comprehension_loads,
            {"x": {"values", "size", "dtype", "device"}, "y": {"referenced"}},
        ),
        (
            _reads_masked_loads,
            {"x": {"device"}, "y": {"values", "size", "stride", "dtype", "device"}},
        ),
        (
            _reads_dynamic,
            {"x": {"size", "stride", "dtype", "device"}, "y": {"size", "stride"}},
        ),
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_reads_besides_loads(kernel, expected):
    """What a fused prologue's stand-in must match: device loads, device-code
    dtypes and static grid bounds read nothing of it; ``x is None`` and a
    missing device load only need it in the call, as does
    ``isinstance(x, torch.Tensor)``; ``x is y``, other type checks and loads in
    two forms (in two loops or branches, with masks, or at each iteration of
    an ``hl.static_range``: ``hl.load(y, [i, j])`` and ``y[i, j]`` in one block
    are one form) read its value; code generation
    may read the device of the first tensor."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")
    from helion._compiler._inductor.template_buffer import _reads_besides_loads

    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.randn(8, 8), torch.randn(8, 8)))
    reads = _reads_besides_loads(bound, ("x", "y"))
    assert {name: set(fields) for name, fields in reads.items()} == expected


def test_prologue_stand_in_order_ignores_the_set_order():
    """The source passed for a fused parameter is the first of
    ``_stand_ins_first``: one with the layout the generated code reads, then
    by name, whatever order Inductor's frozenset of sources iterates in."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")
    from helion._compiler._inductor.template_buffer import _LAYOUT_FIELDS
    from helion._compiler._inductor.template_buffer import _stand_ins_first

    def buffer(size: list[int], stride: list[int]) -> ir.Buffer:
        layout = ir.FixedLayout(torch.device("cpu"), torch.float32, size, stride)
        return ir.Buffer(name=None, layout=layout)

    # ``flip(x) + b`` into a parameter laid out like x: the stand-in x sorts
    # after the bias by name.
    buffers = {"arg_b": buffer([64], [1]), "buf_x": buffer([64, 64], [64, 1])}
    producer = buffer([64, 64], [64, 1])
    with V.set_graph_handler(SimpleNamespace(try_get_buffer=buffers.get)):
        for sources in (("arg_b", "buf_x"), ("buf_x", "arg_b")):
            assert _stand_ins_first(sources, producer, _LAYOUT_FIELDS) == (
                "buf_x",
                "arg_b",
            )
            # Nothing read: every source qualifies; the whole layout still
            # comes first.
            assert _stand_ins_first(sources, producer, ()) == ("buf_x", "arg_b")


def test_a_matching_flexible_source_is_frozen():
    """An intermediate buffer's layout is decided after lowering, where the
    stand-in check runs: one that matches as it stands can stand in and is
    frozen, so it stays a match; one that does not match stays flexible."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")
    from helion._compiler._inductor.template_buffer import _LAYOUT_FIELDS
    from helion._compiler._inductor.template_buffer import _VALUES
    from helion._compiler._inductor.template_buffer import _ensure_stand_in

    cpu = torch.device("cpu")
    laid_out = ir.Buffer(
        name=None, layout=ir.FixedLayout(cpu, torch.float32, [64, 64], [64, 1])
    )

    def producer(*sources: str) -> SimpleNamespace:
        reads = {MemoryDep(name, sympy.Integer(0), (), ()) for name in sources}
        return SimpleNamespace(
            get_read_writes=lambda: SimpleNamespace(reads=reads),
            get_size=laid_out.get_size,
            get_stride=laid_out.get_stride,
            get_dtype=laid_out.get_dtype,
            get_device=laid_out.get_device,
        )

    def flexible(size: list[int]) -> ir.Buffer:
        return ir.Buffer(name=None, layout=ir.FlexibleLayout(cpu, torch.float32, size))

    buffers = {"buf_bias": flexible([64]), "buf_r": flexible([64, 64])}
    with V.set_graph_handler(SimpleNamespace(try_get_buffer=buffers.get)):
        assert not _ensure_stand_in(producer("buf_bias"), _LAYOUT_FIELDS)
        assert not _ensure_stand_in(producer("buf_r"), {*_LAYOUT_FIELDS, _VALUES})
        assert all(
            isinstance(buf.get_layout(), ir.FlexibleLayout) for buf in buffers.values()
        )
        assert _ensure_stand_in(producer("buf_bias", "buf_r"), _LAYOUT_FIELDS)
    assert isinstance(buffers["buf_r"].get_layout(), ir.FixedLayout)
    assert isinstance(buffers["buf_bias"].get_layout(), ir.FlexibleLayout)


@helion.kernel(backend="triton", autotune_effort="none")
def _a_row_at_an_int_argument_in_two_reductions(
    x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, i: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(1)):
        row = x[i, tile, :]
        low[tile] = row.sum(-1)
        high[tile] = row.amax(-1)
    return low


@helion.kernel(backend="triton", autotune_effort="none")
def _rows_at_two_int_arguments(
    x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, i: int, j: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(1)):
        low[tile] = x[i, tile]
        high[tile] = x[j, tile] + 1.0
    return low


def _code_with_a_prologue_fused_into_x(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config
) -> str:
    """``kernel``'s code as Inductor renders it with a prologue fused into
    ``x``: its loads of ``x`` go through
    ``HelionTemplateBuffer._codegen_prologue_fusion``.  The template buffer is
    a stand-in that holds the fusion metadata alone, which is all that the
    method reads of it."""
    from helion._compiler._inductor import template_buffer

    metadata = template_buffer._FusionMetadata(
        epilogue_idx_by_param={},
        epilogue_keep_store=set(),
        prologue_vars={"x": {"result": "x_res", "xindex": "x_idx", "xmask": "x_msk"}},
        prologue_fused_params={"x"},
        prologue_has_source={"x"},
    )
    load_transform = functools.partial(
        template_buffer.HelionTemplateBuffer._codegen_prologue_fusion,
        SimpleNamespace(_fusion_metadata=metadata),
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        root = template_buffer.render_inductor_ast(
            bound, config, symbolic_input_layouts=False, load_transform=load_transform
        )
    return template_buffer.unparse(root, output_origin_lines=False)


def _a_row_in_two_reductions_args(
    row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """The arguments of ``_a_row_at_an_int_argument_in_two_reductions``: ``x``
    is three rows inside a buffer of five, so that a row counted from the wrong
    end reads the buffer and not memory outside it."""
    buffer = torch.arange(5 * 8 * 4, dtype=torch.float32).reshape(5, 8, 4)
    buffer = buffer * 0.25 - 3.0
    return buffer[1:4], torch.zeros(8), torch.zeros(8), row


def _a_row_in_two_reductions_code() -> str:
    """The code of ``_a_row_at_an_int_argument_in_two_reductions`` with a
    prologue fused into ``x`` and both reductions rolled, rendered once for the
    module: the row is an int argument, and its cases run that one code."""
    if not _A_ROW_IN_TWO_REDUCTIONS_CODE:
        _A_ROW_IN_TWO_REDUCTIONS_CODE.append(
            _code_with_a_prologue_fused_into_x(
                _a_row_at_an_int_argument_in_two_reductions,
                _a_row_in_two_reductions_args(1),
                helion.Config(block_sizes=[8], reduction_loops=[2]),
            )
        )
    return _A_ROW_IN_TWO_REDUCTIONS_CODE[0]


_A_ROW_IN_TWO_REDUCTIONS_CODE: list[str] = []


@onlyBackends(["triton"])
@skipIfRefEager("renders compiled code, which ref mode does not build")
@pytest.mark.parametrize("row", [1, -1])
def test_a_fused_input_loaded_at_two_sites_through_an_int_argument(
    row: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The load sites of a fused prologue have one subscript, which
    ``_codegen_prologue_fusion`` checks by the text of their indexes.  An int
    argument may be negative, so its index is counted from the end by a
    select.  Written as a statement, the select has a new name at each site,
    and one load that two rolled reductions each emit would fail the check
    with indexes that are equal.  For this check the select is part of the
    index expression: the two sites compare equal, and the kernel computes
    eager's values at a row counted from either end."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")
    code = _a_row_in_two_reductions_code()
    # One placeholder in each reduction's loop: neither is in the other's block.
    assert code.count("<LOAD_INPUT_x>") == 2, code
    # Inductor's hook writes the fused prologue in the placeholder's place.
    # Here the prologue doubles ``x``.
    code = code.replace(
        "<LOAD_INPUT_x>",
        "x_res = tl.load(x + x_idx, None if x_msk is True else x_msk) * 2.0",
    )
    x, low, high, _ = args = _a_row_in_two_reductions_args(row)
    interpret_triton_selection(code, args, tmp_path / "fused.py", monkeypatch)
    assert torch.equal(low, (2.0 * x[row]).sum(-1))
    assert torch.equal(high, (2.0 * x[row]).amax(-1))


@onlyBackends(["triton"])
@skipIfRefEager("renders compiled code, which ref mode does not build")
def test_an_inductor_fusion_takes_a_parameter_named_like_a_helper() -> None:
    """The module that Inductor renders with a fused prologue gets its
    imports while it holds the fusion's placeholders, which are names in the
    tree and no identifiers."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")

    @helion.kernel(backend="triton", autotune_effort="none")
    def a_row(
        x: torch.Tensor, helion_prefetch_code: torch.Tensor, high: torch.Tensor, i: int
    ) -> torch.Tensor:
        for tile in hl.tile(x.size(1)):
            row = x[i, tile, :]
            helion_prefetch_code[tile] = row.sum(-1)
            high[tile] = row.amax(-1)
        return helion_prefetch_code

    code = _code_with_a_prologue_fused_into_x(
        a_row,
        _a_row_in_two_reductions_args(1),
        helion.Config(block_sizes=[8], reduction_loops=[2]),
    )
    assert "<LOAD_INPUT_x>" in code
    assert "helion_prefetch_code" in code
    assert "import prefetch_code" not in code


@onlyBackends(["triton"])
@skipIfRefEager("renders compiled code, which ref mode does not build")
def test_fused_loads_at_two_int_arguments_keep_failing_the_check() -> None:
    """The select as an expression does not blind the check of a fused
    prologue's load sites: loads at two different int arguments have two
    index texts."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")
    with pytest.raises(exc.InductorLoweringError, match="different subscripts"):
        _code_with_a_prologue_fused_into_x(
            _rows_at_two_int_arguments,
            (torch.zeros(3, 8), torch.zeros(8), torch.zeros(8), 1, 0),
            helion.Config(block_sizes=[8]),
        )


def test_a_cached_fusion_winner_that_the_render_refuses_is_tuned_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fusion autotuning takes a stored winner that the fused render refuses
    (``BackendUnsupported``) as ``BoundKernel.autotune`` does: one forced
    search, whose winner replaces the config kept for the binding and the
    fusion key, which answers the later lowerings.  A winner that is refused
    as well, a selection that is no cache hit and a refusal where the
    application asserts cache hits raise, with no search behind them.
    A refused hit that no search answered is not kept: the next lowering
    asks again.  The template and its binding are stand-ins: the path runs
    under ``torch.compile`` on a device."""
    if not _compat.supports_torch_compile_template_lowering():
        pytest.skip("this PyTorch build lacks Helion's template lowering")

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    class Rendered(Exception):
        pass

    def lowering(
        *,
        searched: int = 16,
        hit: bool = True,
        ends: tuple[BaseException, ...] = (),
    ) -> tuple[HelionTemplateBuffer, list[bool], object]:
        calls: list[bool] = []
        stored = helion.Config(block_sizes=[8])
        raises = list(ends)

        def autotune(adapter: object, args: object, *, force: bool) -> helion.Config:
            calls.append(force)
            if force:
                if raises:
                    raise raises.pop(0)
                return helion.Config(block_sizes=[searched])
            if hit:
                # What ``AutotuneCacheBase.autotune`` does on a hit.
                adapter._selected_from_cache = stored  # type: ignore[attr-defined]
            return stored

        class Bound:
            settings = SimpleNamespace(
                torch_compile_fusion=True,
                autotune_with_torch_compile_fusion=True,
                force_autotune=False,
            )
            # (no device check and no load through a pointer: such a kernel
            # is not searched from here)
            host_function = SimpleNamespace(
                device_ir=SimpleNamespace(has_assertions=False, graphs=())
            )
            reads_inductor_call_facts = False
            env = SimpleNamespace(
                backend=SimpleNamespace(autotune=autotune), process_group_name=None
            )

            # (a kernel that searches: its refusals are no default's)
            kernel = SimpleNamespace(_fixed_config_kind=lambda force: None)
            _with_fallback = BoundKernel._with_fallback

            def _user_provided_config(self) -> None:
                return None

        bound = Bound()
        template = HelionTemplateBuffer.__new__(HelionTemplateBuffer)
        template._helion_kernel = SimpleNamespace(name="k")  # type: ignore[assignment]
        template._bound_kernel = bound  # type: ignore[assignment]
        template._autotune_args = (torch.empty(4),)
        template._shared_views = False
        return template, calls, bound

    def render(
        self: HelionTemplateBuffer,
        config: helion.Config,
        *,
        rename_with_placeholders: bool,
    ) -> None:
        if config.block_sizes == [8]:
            raise exc.BackendUnsupported("test", "a block of 8 (test)")
        raise Rendered(config.block_sizes)

    monkeypatch.setattr(
        HelionTemplateBuffer, "_tuning_kernel", lambda self: self._bound_kernel
    )
    monkeypatch.setattr(
        HelionTemplateBuffer,
        "_call_facts",
        lambda self, tuner: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        HelionTemplateBuffer,
        "_make_bench_kernel_factory",
        lambda self, hook_outputs: lambda config: (lambda *args: None, None),
    )
    monkeypatch.setattr(HelionTemplateBuffer, "_build_and_unparse", render)
    hooks = {"epilogue": "relu"}

    def kept(bound: object) -> list[list[int]]:
        return [
            config.block_sizes
            for config in HelionTemplateBuffer._fusion_config_cache[bound].values()
        ]

    # The hit is refused: one forced search, and its winner is kept.
    template, calls, bound = lowering()
    for _ in range(2):
        with pytest.raises(Rendered, match="16"):
            template._finalize_codegen(hooks)
    assert calls == [False, True]
    assert kept(bound) == [[16]]
    # A winner that is refused as well: its refusal, and no second search.
    template, calls, bound = lowering(searched=8)
    for _ in range(2):
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            template._finalize_codegen(hooks)
    assert calls == [False, True]
    # A search that raises: its error, then the refusal with no search.
    template, calls, bound = lowering(ends=(exc.NoConfigFound(),))
    with pytest.raises(exc.NoConfigFound):
        template._finalize_codegen(hooks)
    with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
        template._finalize_codegen(hooks)
    assert calls == [False, True]
    assert kept(bound) == [[8]]
    # A search that was interrupted is no answer: the next lowering asks
    # the cache and tunes again.
    template, calls, bound = lowering(ends=(KeyboardInterrupt(),))
    with pytest.raises(KeyboardInterrupt):
        template._finalize_codegen(hooks)
    assert kept(bound) == []
    with pytest.raises(Rendered, match="16"):
        template._finalize_codegen(hooks)
    assert calls == [False, True, False, True]
    assert kept(bound) == [[16]]
    # A selection that is no cache hit raises, and is kept as before.
    template, calls, bound = lowering(hit=False)
    with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
        template._finalize_codegen(hooks)
    assert calls == [False]
    assert kept(bound) == [[8]]
    # A hit where the application asserts that no search runs raises, and
    # is tuned again once the application no longer does.
    template, calls, bound = lowering()
    monkeypatch.setenv("HELION_ASSERT_CACHE_HIT", "1")
    with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
        template._finalize_codegen(hooks)
    assert calls == [False]
    assert kept(bound) == []
    monkeypatch.delenv("HELION_ASSERT_CACHE_HIT")
    with pytest.raises(Rendered, match="16"):
        template._finalize_codegen(hooks)
    assert calls == [False, False, True]
    assert kept(bound) == [[16]]
