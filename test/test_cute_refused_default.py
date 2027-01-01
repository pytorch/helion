"""What a kernel runs without a search where CuTe refuses its default."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.cute.backend import CuteBackend
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.inductor_cpu import inspect_schedule
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

# (a PyTorch without the lowering has no module for it)
if supports_torch_compile_template_lowering():
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
    from helion._compiler._inductor.template_buffer import _FusionMetadata

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("compiles no config"),
]
needs_graph = pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="calls the kernel eagerly"
)


def _add_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        out[i, j] = out[i, j] + torch.relu(x[i, j])


# Four elements to a load and a store.  Another tile keeps these packets apart from the
# default, which a kernel does not name.
_PACKETS = helion.Config(
    block_sizes=[32, 128],
    num_threads=[2, 128],
    cute_vector_widths=[1, 4],
    flatten_loops=[True],
)
_REFUSAL = "an access of out"


def _kernel(**settings: object) -> helion.Kernel:
    options = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
    return helion.kernel(_add_into, **{**options, **settings})


def _tensors(dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """(CuTe refuses packets of FP64 in an update in place.  Those of FP32 run, if no two
    elements of ``out`` lie at one address.)"""
    return torch.zeros(3887, 256, dtype=dtype), torch.zeros(3887, 256, dtype=dtype)


def _blocks(bound: object) -> list[int]:
    return bound._config.block_sizes


def _rendered(call: Callable[..., object], *args: torch.Tensor) -> list[str]:
    """The code that Inductor gets for each kernel in ``call``."""
    codes: list[str] = []

    def render(graph) -> None:
        for node in graph.scheduler.nodes:
            template = node.get_template_node()
            if isinstance(template, HelionTemplateBuffer):
                template._fusion_metadata = _FusionMetadata({}, set(), {}, set(), set())
                template._prologue_source_buffers = {}
                template._extra_params = []
                codes.append(template._finalize_codegen({}).source)
                # The kernel's own calls may still run what a graph cannot.
                assert not template._bound_kernel._default_fallbacks

    backend = inspect_schedule(render, execute=False)
    # (Inductor trusts the address of no CPU input.)
    with patch("torch._inductor.graph.should_assume_input_aligned", lambda x: True):
        torch.compile(call, backend=backend, fullgraph=True)(*args)
    return codes


def test_every_way_to_an_unsearched_config_falls_back() -> None:
    """A lane could store an element of ``out`` before another one has loaded it, so
    CuTe refuses the packets of this kernel's default.  Its calls run the config of a
    search's baseline instead.  Without the same elsewhere ``bound.to_code()`` raises,
    and so does ``kernel.autotune(args)``, which searches nothing here."""
    with cpu_render_target():
        args = _tensors()
        called = _kernel()._bind_isolated(args)
        spec = called.config_spec
        reference, default = spec.autotune_reference_config(), spec.default_config()
        assert default != reference
        with pytest.raises(exc.BackendUnsupported, match=_REFUSAL):
            called.to_code(default)
        called.ensure_config_exists(args)
        assert called._config == reference

        code = called.to_code(reference)
        assert _kernel()._bind_isolated(args).to_code() == code
        fresh = _kernel()._bind_isolated(args)
        fresh.compile_config()
        assert fresh.has_compiled_config(reference)
        # What has run is found without its config.
        assert fresh.get_cached_path() == fresh.get_cached_path(reference) is not None
        for force in (False, True):
            tuned = _kernel()._bind_isolated(args)
            assert tuned.autotune(args, force=force) == tuned._config == reference


@needs_graph
def test_a_compiled_function_falls_back_as_the_call_does() -> None:
    """The render of a graph took the default as it is, and raised where the kernel had
    not been called before."""

    def call(x, out):
        kernel(x, out)
        return out + 1

    with cpu_render_target():
        kernel = _kernel()
        bound = kernel._bind_isolated(_tensors())
        reference = bound.config_spec.autotune_reference_config()
        assert bound.config_spec.default_config() != reference
        rows, columns = reference.block_sizes
        (code,) = _rendered(call, *_tensors())
        assert f"block=({rows}, {columns}, 1)" in code


@needs_graph
def test_a_graph_chooses_again_for_a_config_that_only_calls_can_run() -> None:
    """A call may know that no two elements of its tensors lie at one address, and then
    its search can pick a config that is refused without that.  A graph took the config
    as it was, and raised.  One that the application has set still raises."""
    args = _tensors(torch.float32)

    def call(x, out):
        kernel(x, out)
        return out + 1

    def searched(
        backend: object, bound: BoundKernel, args: object, **kwargs: object
    ) -> helion.Config:
        return bound.config_spec.autotune_reference_config()

    with cpu_render_target(), patch.object(CuteBackend, "autotune", searched):
        kernel = _kernel(autotune_effort="quick")
        bound = kernel.bind(args)
        rows, columns = bound.config_spec.autotune_reference_config().block_sizes
        assert [rows, columns] != _PACKETS.block_sizes
        bound._config_in_place = _PACKETS, False
        bound.to_code(_PACKETS)
        (code,) = _rendered(call, *args)
        assert f"block=({rows}, {columns}, 1)" in code
        # The calls keep theirs.
        assert bound._config_in_place == (_PACKETS, False)
        bound._config_in_place = _PACKETS, True
        with pytest.raises(BackendCompilerFailed, match=_REFUSAL):
            _rendered(call, *args)
        # No code is generated to ask, where it does not depend on the graph.
        bound._config_in_place = _PACKETS, False
        bound.reads_inductor_call_facts = False
        with patch.object(HelionTemplateBuffer, "_renders") as renders:
            _rendered(call, *args)
        renders.assert_not_called()


def test_a_config_of_the_application_is_not_replaced() -> None:
    """Each of these ran another config than the one it was told to, if a refusal fell
    back whatever was refused."""
    with cpu_render_target():
        args = _tensors()
        given = _kernel(config=_PACKETS)._bind_isolated(args)
        named = _kernel()._bind_isolated(args)
        placed = _kernel()._bind_isolated(args)
        placed._config_in_place = _PACKETS, True
        for generate in (
            given.to_code,
            given.compile_config,
            lambda: given.autotune(args, force=False),
            lambda: named.to_code(_PACKETS),
            lambda: named.set_config(_PACKETS),
            placed.to_code,
            placed.compile_config,
        ):
            with pytest.raises(exc.BackendUnsupported, match=_REFUSAL):
                generate()
        # Each rank would choose for itself.
        ranked = _kernel()._bind_isolated(args)
        ranked.env.process_group_name = "ranks"
        with pytest.raises(exc.BackendUnsupported, match=_REFUSAL):
            ranked.to_code()
        # A forced call sets the given config aside and, without a search, runs the default.
        assert given.autotune(args, force=True) == given._config
        reference = given.config_spec.autotune_reference_config()
        assert _blocks(given) == reference.block_sizes


@pytest.mark.cuda
@skipIfNotCUDA()
@skipUnlessCuteAvailable("launches the kernels")
@pytest.mark.parametrize(
    "first", ["call", pytest.param("graph", marks=needs_graph), "autotune", "multi"]
)
def test_an_update_in_place_runs_without_a_search(first: str) -> None:
    kernel = _kernel()

    def call(x, out):
        kernel(x, out)
        return out + 1

    def tensors(rows: int = 3887) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.randn(rows, 256, device=DEVICE), torch.randn(
            rows, 256, device=DEVICE
        )

    if first == "call":
        kernel(*tensors())
    elif first == "autotune":
        kernel.autotune(tensors())
    elif first == "multi":
        config = kernel.autotune_multi([tensors(), tensors(2048)])
        assert all(bound._config == config for bound in kernel._bound_kernels.values())
    for function in (torch.compile(call, backend="inductor"), call):
        x, out = tensors()
        expected = out + torch.relu(x)
        result = function(x, out)
        assert torch.equal(out, expected)
        assert torch.equal(result, expected + 1)
