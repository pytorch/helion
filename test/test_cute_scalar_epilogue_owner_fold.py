from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

from .cute_population_contracts import _target
from .test_cute_rolled_online_epilogue import _config as row_config
from .test_cute_rolled_online_epilogue import _program
from .test_cute_rolled_online_epilogue import row_logsumexp
import helion
from helion import exc
from helion._compiler.cute import scalar_epilogue
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion._compiler.device_function import DeviceFunction


def _config(owner: bool | None = True, *, rows: int = 1) -> helion.Config:
    config = row_config(rows=rows, threads=256, cluster=8)
    config.config.update(
        cute_lane_layouts=["strided", "blocked"],
        cute_register_row=True,
        cute_register_row_tensor_copy=True,
        cute_warp_fp32_redux=True,
    )
    if owner is not None:
        config.config["cute_scalar_epilogue_owner_fold"] = owner
    return config


def _pair_call(device: ast.FunctionDef) -> ast.Call:
    return next(
        node
        for node in ast.walk(device)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_cute_grouped_reduce_cluster_warp_online_pair"
    )


def test_proved_final_result_gets_owner_keyword() -> None:
    code, device = _program(columns=128256, config=_config())
    call = _pair_call(device)
    assert any(
        keyword.arg == "owner_only" and ast.unparse(keyword.value) == "True"
        for keyword in call.keywords
    )
    assert code.count("_cute_complete_row_tensor_copy(") == 1
    assert "group_span=256, cluster_n=8" in code


def test_unproven_launch_shape_leaves_the_body_alone() -> None:
    # ``thread_block_dims=None`` (an unproven launch shape) is not a
    # ``(1, 1, 1)`` launch: the pass hands the body back before it reads the
    # environment or the device function.
    body = ast.parse("x = cute.arch.thread_idx()[0]\ny = x + 1").body
    fn = cast("DeviceFunction", SimpleNamespace())
    assert scalar_epilogue.lower_scalar_epilogue(body, fn, None, None, set()) is body


def test_default_and_false_preserve_original_kernel_code() -> None:
    missing, _ = _program(columns=128256, config=_config(None))
    disabled, _ = _program(columns=128256, config=_config(False))
    assert missing == disabled
    assert "owner_only=" not in missing


def test_multirow_mapping_retains_all_receivers() -> None:
    code, _ = _program(columns=32000, config=_config(rows=2))
    assert "owner_only=" not in code


@pytest.mark.parametrize(
    "mutation", ["prefix_write", "thread_value", "later_collective"]
)
def test_unproved_scalar_suffix_retains_all_receivers(mutation: str) -> None:
    original = scalar_epilogue.lower_scalar_epilogue

    def change(body, *args):
        if mutation == "prefix_write":
            body.insert(
                0, ast.parse("(x.iterator + 0).store(cutlass.BFloat16(1))").body[0]
            )
        elif mutation == "thread_value":
            body.append(ast.parse("varying = cute.arch.thread_idx()[0]").body[0])
        else:
            body.append(
                ast.parse(
                    "later = cute.arch.warp_reduction_sum(cutlass.Float32(1))"
                ).body[0]
            )
        return original(body, *args)

    with patch.object(scalar_epilogue, "lower_scalar_epilogue", change):
        code, _ = _program(columns=128256, config=_config())
    assert "owner_only=" not in code


@pytest.mark.parametrize(
    ("bound", "one_variable", "folded"),
    [
        ("w", False, False),  # the spelling that the epilogue reads
        ("w_1", True, False),  # another spelling of that variable
        ("w_1", False, True),  # another variable
    ],
)
def test_a_variable_bound_per_thread_is_no_uniform_input_under_any_spelling(
    bound: str, one_variable: bool, folded: bool
) -> None:
    # The pass runs ahead of the final rename, where a variable that a branch
    # or a loop joins has several names.  The epilogue reads ``w``, bound to
    # a uniform value at the top; a branch ahead of the collective binds
    # ``bound`` per thread.
    original = scalar_epilogue.lower_scalar_epilogue

    def change(body, fn, *args):
        per_thread = "cutlass.Float32(cute.arch.thread_idx()[0])"
        body.insert(0, ast.parse(f"if True:\n    {bound} = {per_thread}").body[0])
        body.insert(0, ast.parse("w = cutlass.Float32(1.0)").body[0])
        body.append(ast.parse("extra = w + cutlass.Float32(1.0)").body[0])
        if one_variable:
            fn.merge_variable_names("w", bound)
        return original(body, fn, *args)

    with patch.object(scalar_epilogue, "lower_scalar_epilogue", change):
        code, _ = _program(columns=128256, config=_config())
    assert ("owner_only=" in code) is folded


def test_flag_requires_scalar_epilogue_proof_control() -> None:
    x = torch.empty((3, 32000), dtype=torch.bfloat16)
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(row_logsumexp, (x,))
        config = _config()
        config.config["cute_scalar_epilogue"] = False
        with pytest.raises(exc.InvalidConfig, match="requires cute_scalar_epilogue"):
            bound.config_spec.normalized_config(config)
        repaired = helion.Config.from_dict(config.config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_scalar_epilogue_owner_fold"] is False


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_flag_is_boolean(value) -> None:
    x = torch.empty((3, 32000), dtype=torch.bfloat16)
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(row_logsumexp, (x,))
        config = _config()
        config.config["cute_scalar_epilogue_owner_fold"] = value
        with pytest.raises(exc.InvalidConfig, match="must be a boolean"):
            bound.config_spec.normalized_config(config)


def test_helper_communication_completes_before_owner_branch() -> None:
    source = Path(scalar_epilogue.__file__).with_name("reduce_helpers.py")
    module = ast.parse(source.read_text())
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_cute_grouped_reduce_cluster_warp_online_pair_body"
    )
    wait = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.arch.mbarrier_wait"
    )
    fold = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "fold_active"
    )
    assert wait < fold
    assert any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "store_shared_remote_f32x2"
        for statement in function.body[:wait]
        for node in ast.walk(statement)
    )
    initialized = {
        ast.unparse(node.targets[0])
        for node in function.body[wait + 1 : fold]
        if isinstance(node, ast.Assign)
    }
    assert {"group_max", "group_sum"} <= initialized
    assert isinstance(function.body[-1], ast.Return)
