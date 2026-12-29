"""Build prompts for the LLM-guided autotuner."""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from ..base_search import normalize_autotune_seed_configs
from .configs import describe_config_space
from .feedback import MAX_CHANGED_FIELDS_PER_CONFIG
from .feedback import format_config_for_prompt
from .profile import prompt_profile
from .workload import compute_workload_hints
from .workload import describe_kernel
from .workload import detect_workload_traits

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..base_search import _AutotunableKernel
    from ..config_spec import ConfigSpec

RETURN_JSON_ONLY = 'Return minified JSON only: {"configs":[...]}'
SHAPE_RULE = (
    "Do not guess field structure: for list-valued fields, emit an explicit JSON "
    "array of the exact required length; if that length is unclear, omit the "
    "field."
)
_ADVANCED_TOGGLE_FIELDS = (
    "range_warp_specializes",
    "range_multi_buffers",
    "range_flattens",
)
_INITIAL_STRATEGY_BASE_LINES = (
    "First analyze the kernel source, input tensors, GPU hardware, and config space.",
    "Cover 3 config families with a rough mix of about 40% near-default safe, 40% balanced throughput, and 20% aggressive configs, while keeping most candidates valid and compilable.",
    "If the kernel structure is unclear, stay closer to default and avoid aggressive coupled changes.",
    (
        "Keep each config sparse: usually 2-6 changed fields, omit unchanged defaults, "
        "and exceed 6 only when several coupled changes are needed for a distinct family."
    ),
)
_FAILURE_HEAVY_REFINEMENT_LINES = (
    "Recent rounds had many failures. Use only the best 1-2 anchors.",
    "At least 80% of configs should be 1-2 field mutations of those anchors.",
)
_DEFAULT_REFINEMENT_LINES = (
    "About two thirds of configs should be 1-field mutations of Anchor 1.",
    "Use most of the rest for 1-2 field mutations of Anchor 2.",
    "Reserve at most a small minority for one clearly different family, not random noise.",
)
_SYSTEM_CONFIG_GUIDANCE = textwrap.dedent("""\
    Use the provided Configuration Space and Default Configuration as the source of truth for:
    - allowed field names and enum values
    - which fields are scalar vs list-valued
    - required list lengths
    - valid ranges and defaults""")

_SYSTEM_OUTPUT_CONTRACT = textwrap.dedent("""\
    Output contract:
    - Return minified JSON on a single line. No markdown, code fences, comments, pretty-printing, or trailing commas.
    - Emit exactly one top-level object: {"configs":[...]} and make every config unique.
    - Do not use Python syntax or expressions such as single-quoted strings or list multiplication like ["pointer"] * 4.
    - Only specify fields you want to change; unspecified = default.
    - Use only field names and enum values that appear in the config space.
    - For list-valued fields, emit an explicit JSON array with the exact required length shown in the config space.
    - Never use a scalar as shorthand for a list-valued field, and never wrap scalar-valued fields in single-element lists.
    - If you are unsure about a field's structure, required list length, or allowed values, omit that field instead of guessing.
    - Use null not None, true/false not True/False.
    - Return ONLY minified JSON: {"configs":[...]}""")


def _section(title: str, body: str) -> str:
    """Render a titled prompt section."""
    return f"## {title}\n{body}"


def _bullet_section(title: str, lines: Sequence[str]) -> str:
    """Render a titled prompt section whose body is a bullet list."""
    return _section(title, "\n".join(f"  - {line}" for line in lines))


def _join_sections(*sections: str) -> str:
    """Join non-empty prompt sections with a blank line."""
    return "\n\n".join(section for section in sections if section)


def _initial_strategy_lines(
    *,
    configs_per_round: int,
    compile_timeout_s: int | None,
    flat_fields: Mapping[str, object],
    backend: str,
) -> list[str]:
    """Build the bullet list used for the initial search-strategy section."""
    profile = prompt_profile(backend)
    lines = [
        (
            f"Generate up to {configs_per_round} UNIQUE candidate configs. "
            "Fewer is better than invalid JSON."
        ),
        *_INITIAL_STRATEGY_BASE_LINES,
        *profile.tiling_family_lines(flat_fields),
        SHAPE_RULE,
        "Do not pretty-print or repeat unchanged defaults.",
        profile.aggressive_knobs_line,
    ]
    if compile_timeout_s is not None:
        lines.append(
            f"Compile timeout is {compile_timeout_s}s, so avoid candidates that are likely to compile very slowly."
        )
    if "indexing" in flat_fields:
        lines.append(
            "If tensor_descriptor is available, treat it as a separate family: include a few configs using it, but keep some pure pointer configs too."
        )
    if "pid_type" in flat_fields:
        lines.append(
            "Include both flat and persistent scheduling families when plausible; do not put every config on the same pid_type."
        )
    if "reduction_loops" in flat_fields:
        lines.append(profile.reduction_span_line)
    if any(name in flat_fields for name in _ADVANCED_TOGGLE_FIELDS):
        lines.append(
            "Use advanced toggles like warp_specialize, multi_buffer, and flatten in only a minority of otherwise sane configs."
        )
    lines.extend(profile.threading_lines(flat_fields))
    return lines


def _refinement_strategy_lines(
    *,
    backend: str,
    compile_timeout_s: int | None,
    failed_count: int,
    total_count: int,
) -> list[str]:
    """Build the bullet list used for the refinement-step section."""
    profile = prompt_profile(backend)
    if total_count > 0 and failed_count * 3 >= total_count:
        lines = list(_FAILURE_HEAVY_REFINEMENT_LINES)
        lines.append(profile.back_off_line)
    else:
        lines = list(_DEFAULT_REFINEMENT_LINES)
    lines.append(profile.attributable_edits_line)
    lines.append(
        "Keep each config sparse: usually 1-4 changed fields, and no more than "
        f"{MAX_CHANGED_FIELDS_PER_CONFIG} unless absolutely necessary."
    )
    lines.append(SHAPE_RULE)
    if compile_timeout_s is not None:
        lines.append(
            f"Keep compile cost in mind: avoid candidates that are likely to exceed the {compile_timeout_s}s compile timeout."
        )
    lines.append(
        "If unsure, return fewer valid configs instead of verbose or malformed JSON."
    )
    return lines


def build_system_prompt(*, backend: str) -> str:
    """Build instructions for the selected backend."""
    profile = prompt_profile(backend)
    key_knobs = [
        "block_sizes: per-dimension tile sizes. Good families usually change them coherently. For kernels with an inner or reduction dimension, very small values there are a separate aggressive family, not the default.",
        profile.threads_knob_line,
        profile.pipeline_knob_line,
        "pid_type: flat, persistent_blocked, and persistent_interleaved are distinct scheduling families when available.",
        "indexing: pointer and tensor_descriptor are distinct families.",
        profile.secondary_knobs_line,
    ]
    heuristics = [
        "analyze the kernel source, input tensors, GPU hardware, and config space to infer likely optimization traits from the code itself and target hardware; if unsure, stay closer to default.",
        profile.powers_of_two_line,
        profile.persistent_heuristic_line,
        "tensor_descriptor is a distinct family from pointer indexing.",
        profile.aggressive_depth_line,
    ]
    guidance = "\n".join(
        [
            "Key knobs:",
            *(f"- {line}" for line in key_knobs),
            "",
            "General heuristics:",
            *(f"- {line}" for line in heuristics),
        ]
    )
    return _join_sections(
        f"You are an expert GPU kernel autotuner for Helion using the {profile.label} backend.",
        _SYSTEM_CONFIG_GUIDANCE,
        guidance,
        _SYSTEM_OUTPUT_CONTRACT,
    )


def build_initial_search_guidance(
    *,
    configs_per_round: int,
    compile_timeout_s: int | None,
    flat_fields: Mapping[str, object],
    backend: str,
) -> str:
    """Build the search-strategy section of the initial prompt."""
    return _bullet_section(
        "Search Strategy",
        _initial_strategy_lines(
            configs_per_round=configs_per_round,
            compile_timeout_s=compile_timeout_s,
            flat_fields=flat_fields,
            backend=backend,
        ),
    )


# One-line purpose for each compiler-owned autotuner heuristic, keyed by the
# heuristic's ``name`` (see helion/_compiler/autotuner_heuristics/). Used to
# annotate the fired-heuristic names surfaced to the LLM. Names without an entry
# still render (with no annotation), so a new heuristic is never silently
# dropped from the prompt.
_HEURISTIC_PURPOSES: Mapping[str, str] = {
    "triton_skinny_gemm": (
        "skinny GEMM (one operand dim >> the other): tile the long dims and "
        "use a deep K tile"
    ),
    "triton_reduction": (
        "reduction kernel: size all live tiles together, choose reduction "
        "persistence or chunking, and scale warps to selected parallel work"
    ),
}


def _config_list_lines(configs: Sequence[Config]) -> str:
    """Render configs as ``  - <config>`` lines for a prompt section."""
    return "\n".join(f"  - {format_config_for_prompt(config)}" for config in configs)


def build_compiler_analysis_section(config_spec: ConfigSpec) -> str:
    """Surface the compiler's fired heuristics and seed configs to the LLM.

    Helion fires eligible heuristics before autotuning; their names and
    analytical seed configs already feed the search seed path. This also shows
    them to the LLM as a structural prior. No-op ("") when nothing fired.
    """
    heuristic_names = config_spec.autotuner_heuristics
    seed_configs = config_spec.compiler_seed_configs
    if not heuristic_names and not seed_configs:
        return ""

    body_parts: list[str] = [
        (
            "Helion's compiler statically analyzed this kernel's structure and "
            "derived the following structural priors. Treat them as strong "
            "starting points: include configs matching these and nearby "
            "mutations before venturing to unrelated families."
        )
    ]
    if heuristic_names:
        name_lines = "\n".join(
            (
                f"  - {name}: {_HEURISTIC_PURPOSES[name]}"
                if name in _HEURISTIC_PURPOSES
                else f"  - {name}"
            )
            for name in heuristic_names
        )
        body_parts.append("Fired compiler heuristics:\n" + name_lines)
    if seed_configs:
        body_parts.append(
            "Compiler-derived seed config(s):\n" + _config_list_lines(seed_configs)
        )
    return _section("Compiler Analysis", "\n".join(body_parts))


def build_author_seed_section(kernel: _AutotunableKernel) -> str:
    """Surface author-provided ``autotune_seed_configs`` to the LLM as an anchor.

    No-op ("") for kernels that declare no seeds.
    """
    seed_configs = normalize_autotune_seed_configs(kernel.settings)
    if not seed_configs:
        return ""
    body = (
        "The kernel author provided the following seed config(s) as a known-good "
        "starting point for this specific kernel. Treat them as a strong prior:\n"
        f"{_config_list_lines(seed_configs)}\n"
        "Include at least one candidate matching each seed exactly, plus several "
        "that explore nearby (small mutations of the seed's fields), before "
        "venturing to unrelated families."
    )
    return _section("Author Seed Configs", body)


def build_initial_prompt(
    *,
    kernel: _AutotunableKernel,
    args: Sequence[object],
    config_spec: ConfigSpec,
    configs_per_round: int,
    compile_timeout_s: int | None,
) -> str:
    """Build the full initial user prompt sent to the LLM."""
    default_config = config_spec.autotune_reference_config()
    flat_fields = config_spec._flat_fields()
    workload_hints = compute_workload_hints(
        args,
        compute_units=config_spec.grid_compute_units(device=kernel.env.device),
        flat_fields=flat_fields,
        backend=config_spec.backend_name,
        workload_traits=detect_workload_traits(kernel, config_spec=config_spec),
    )
    guidance = build_initial_search_guidance(
        configs_per_round=configs_per_round,
        compile_timeout_s=compile_timeout_s,
        flat_fields=flat_fields,
        backend=config_spec.backend_name,
    )
    default_section = (
        _section("Default Configuration", format_config_for_prompt(default_config))
        + workload_hints
    )
    task_section = (
        "Suggest the first batch of configs. Include both near-default and exploratory candidates. "
        f"{RETURN_JSON_ONLY}"
    )
    return _join_sections(
        describe_kernel(kernel, args),
        _section("Configuration Space", describe_config_space(config_spec)),
        default_section,
        build_compiler_analysis_section(config_spec),
        build_author_seed_section(kernel),
        guidance,
        _section("Task", task_section),
    )


def build_refinement_prompt(
    *,
    backend: str,
    configs_per_round: int,
    compile_timeout_s: int | None,
    failed_count: int,
    total_count: int,
    search_state: str,
    anchor_configs: str,
    results: str,
    top_patterns: str,
    failed_patterns: str,
) -> str:
    """Build the refinement prompt sent after each benchmarking round."""
    task_section = (
        f"Suggest up to {configs_per_round} NEW UNIQUE configs around the anchors above. "
        "Avoid the failed patterns above and favor targeted edits with attributable effects. "
        f"{RETURN_JSON_ONLY}"
    )
    return _join_sections(
        _section("Search State", search_state),
        _section("Anchor Configs", anchor_configs),
        _section("Results (best first)", results),
        _section("Top Config Patterns", top_patterns),
        _section("Failed Config Patterns", failed_patterns),
        _bullet_section(
            "Next Step",
            _refinement_strategy_lines(
                backend=backend,
                compile_timeout_s=compile_timeout_s,
                failed_count=failed_count,
                total_count=total_count,
            ),
        ),
        _section("Task", task_section),
    )
