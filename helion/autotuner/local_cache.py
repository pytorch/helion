from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
import enum
import hashlib
import inspect
import itertools
import json
import logging
import operator
import os
from pathlib import Path
import platform
import textwrap
from typing import TYPE_CHECKING
from typing import cast
import uuid

import torch
from torch._inductor.runtime.cache_dir_utils import cache_dir

from .._compat import extract_device
from .._compat import get_device_name
from ..runtime.config import Config
from ..runtime.config import _config_key
from ..runtime.config_cache import ConfigSet
from ..runtime.cute.structural_config import decode_structural_policy
from ..runtime.structural_policy import bound_structural_policy
from ..runtime.structural_policy import require_same_structural_policy
from .accuracy import keyable_accuracy_check
from .base_cache import AutotuneCacheBase
from .base_cache import LooseAutotuneCacheKey
from .base_cache import StrictAutotuneCacheKey
from .base_cache import _field_text
from .base_cache import _requires_uncached_tuning
from .base_cache import _UncachedAutotuneCache
from .base_search import PopulationBasedSearch
from .benchmark_provider import LocalBenchmarkProvider
from .benchmarking import _resolve_l2_flush_mode
from .benchmarking import final_selection_l2_flush_mode
from .callbacks import callback_policy
from .callbacks import search_callbacks
from .config_fragment import IntegerFragment
from .config_fragment import _same_search_value

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Callable

    from ..runtime.settings import Settings
    from ..runtime.structural_policy import StructuralPolicy
    from .base_search import BaseSearch
    from .config_fragment import ConfigSpecFragment

log: logging.Logger = logging.getLogger(__name__)


class _UncacheableSearchPolicy(TypeError):
    pass


def _uncacheable_search_policy(autotuner: BaseSearch) -> dict[str, str]:
    autotuner._search_policy_cacheable = False
    nonce = getattr(autotuner, "_uncacheable_search_policy_nonce", None)
    if nonce is None:
        nonce = str(uuid.uuid4())
        autotuner._uncacheable_search_policy_nonce = nonce
    return {"uncacheable_nonce": nonce}


def _search_policy_json_value(
    value: object, active_containers: set[int] | None = None
) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, type):
        return {"type": f"{value.__module__}.{value.__qualname__}"}

    active = set() if active_containers is None else active_containers
    value_id = id(value)
    if value_id in active:
        raise _UncacheableSearchPolicy("recursive policy value")
    active.add(value_id)
    try:
        if isinstance(value, Config):
            return {
                "type": "helion.runtime.config.Config",
                "fields": _search_policy_json_value(value.config, active),
            }
        if isinstance(value, enum.Enum):
            return {
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": _search_policy_json_value(value.value, active),
            }
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {
                    field.name: _search_policy_json_value(
                        getattr(value, field.name), active
                    )
                    for field in dataclasses.fields(value)
                },
            }
        if isinstance(value, Mapping):
            if not all(isinstance(key, str) for key in value):
                raise _UncacheableSearchPolicy("mapping keys must be strings")
            return {
                key: _search_policy_json_value(item, active)
                for key, item in sorted(value.items())
            }
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return [_search_policy_json_value(item, active) for item in value]
        raise _UncacheableSearchPolicy(
            "unsupported policy value "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )
    finally:
        active.remove(value_id)


# Version of the bank-cycle timing policy: part of the cache identity of
# every search with rotating input banks (``autotune_benchmark_input_banks``
# above one), whatever the backend, the kernel family or the cache (local,
# remote, AOT), and of no one-bank search. What it stands for:
# - A bank cycle's reading is the central mean of its window's event times
#   instead of their median (``benchmarking.central_mean``: the samples that
#   did not stall, without their lowest and highest tenth), and the final
#   selection breaks ties between the medians of its rounds by the mean of
#   the rounds. Both change which config such a search returns.
# - A search re-times its members in two windows of the candidates' length
#   and reads each as the median of those and the reading it had, instead of
#   reading one window four times as long
#   (``PopulationBasedSearch._bank_cycle_retimings``): the readings its
#   paths start from and move by, so the configs it visits and returns.
# - In ``l2_flush_mode="off"`` with no second L2 regime, final selection
#   breaks sustained ties within ``tie_tolerance`` whose short search readings
#   diverge by more than ``tie_tolerance`` with alternating rested burst
#   windows, avoiding lower-IPC power-capped picks that regress at boost
#   clocks.
# A change to any of these takes the next number.
_BANK_TIMING_VERSION = 2


def _hash_search_policy(encoded: bytes, banks: int = 1) -> str:
    # Includes default one-bank searches: old winners may have been validated
    # with changed metadata identity, uncloned callback captures, or undetected
    # writes to callback-only operands (including with custom accuracy checks),
    # or callbacks whose shared closure cells were split by partial cloning
    # or serialization to the benchmark worker.
    version = b"helion.input_clone.v6\0"
    if banks > 1:
        # Bank searches alone also carry their timing policy's version.
        version += b"helion.bank_timing.v%d\0" % _BANK_TIMING_VERSION
    return hashlib.sha256(version + encoded).hexdigest()


def _accuracy_partition(settings: Settings) -> str:
    """Keep unchecked winners out of every search that validates candidates.

    Neither the default nor a disabled check may use their former shared
    key. There is no record of which check wrote an entry under that key.
    An enabled AccuracyCheck already has a key of its own.
    """
    if not settings.autotune_accuracy_check:
        return "helion.accuracy.disabled.v1"
    check = keyable_accuracy_check(settings)
    parts = (
        settings.autotune_baseline_atol,
        settings.autotune_baseline_rtol,
        settings.autotune_baseline_fn is not None,
        settings.autotune_baseline_accuracy_check_fn is not check,
    )
    if (
        settings.autotune_fp8_accuracy == "bitwise"
        and settings.autotune_baseline_accuracy_check_fn is None
        and (settings.autotune_baseline_atol, settings.autotune_baseline_rtol) != (0, 0)
    ):
        # (Without a key of their own, these searches would take winners that passed
        # within an ulp, or by the tolerances of an fp32 argument. Zero tolerances ask
        # for identical bytes too, and an own check reads neither.)
        parts = (*parts, "bitwise")
    if parts == (None, None, False, False):
        return "helion.accuracy.default.v1" if check is None else ""
    return f"helion.tolerances.v1:{parts!r}"


def _explicit_aot_policy(autotuner: BaseSearch) -> dict[str, object]:
    # Explicit AOT artifacts belong to the user's kernel/data namespace.
    # Provider changes require regeneration. _callback_partition adds the
    # identities of filters and timers to this policy as to any other.
    autotuner._search_policy_cacheable = False
    accuracy = keyable_accuracy_check(autotuner.settings)
    partition = _accuracy_partition(autotuner.settings)
    return {
        **({"accuracy_partition": partition} if partition else {}),
        "schema": "explicit_aot_artifact_v1",
        "search_class": f"{type(autotuner).__module__}.{type(autotuner).__qualname__}",
        "input_banks": autotuner.settings.autotune_benchmark_input_banks,
        "accuracy_check": (
            accuracy.cache_policy()
            if accuracy is not None and autotuner.settings.autotune_accuracy_check
            else None
        ),
    }


def _callback_partition(autotuner: BaseSearch) -> str | None:
    """Keep the filter and timer together, including their shared state."""
    callbacks = search_callbacks(autotuner.settings)
    if callbacks[0] is None and callbacks[1] is None:
        return ""
    digest, _callbacks = callback_policy(callbacks)
    return f"helion.callbacks.v2:{digest}" if digest is not None else None


@dataclasses.dataclass(frozen=True)
class _SearchPolicy:
    winner: str
    measurement: str
    replay_filter: bool
    has_callbacks: bool


def _search_policy_hash(
    autotuner: BaseSearch,
    *,
    cute_flash_search_enabled: bool,
    explicit_aot: bool = False,
) -> str:
    """``_search_and_timing_policy_hash``, and whether the search follows its
    L2 flushes with the sweep (``autotune_l2_flush_sweep``): such a search
    ranks hinted candidates without the L2 lines their earlier calls pinned,
    so its winners get keys of their own, which neither a search without the
    sweep reads nor it reads theirs. The sweep leaves the identifiers of
    explicit AOT artifacts unchanged. The winners of a search with a filter or
    a benchmark function of the user's (``_callback_partition``) have keys and
    identifiers of their own as well: another search's winner can be a config
    that the filter drops.
    """
    return _search_policy(
        autotuner,
        cute_flash_search_enabled=cute_flash_search_enabled,
        explicit_aot=explicit_aot,
    ).winner


def _search_policy(
    autotuner: BaseSearch,
    *,
    cute_flash_search_enabled: bool,
    explicit_aot: bool,
    freeze_measurement_callbacks: Callable[[str], str] | None = None,
) -> _SearchPolicy:
    """Fingerprint the callbacks once, before search or specialization can
    change their state. AOT can time a proposal without reusing its winner.
    """
    partition = _accuracy_partition(autotuner.settings)
    callbacks = _callback_partition(autotuner)
    proposals = callbacks
    replay_filter = (
        explicit_aot and autotuner.settings.autotune_config_filter is not None
    )
    if callbacks is None:
        callbacks = _uncacheable_search_policy(autotuner)["uncacheable_nonce"]
        if explicit_aot:
            # Preserve every identifiable part, e.g. a known filter with
            # an opaque timer.
            known = tuple(
                callback_policy(fn, warn=False)[0] if fn is not None else "absent"
                for fn in search_callbacks(autotuner.settings)
            )
            proposals = f"helion.proposals.v1:{known!r}"
            callbacks = f"{proposals}:{callbacks}"
    if freeze_measurement_callbacks is not None:
        # Only the callback part of the proposal policy spans the sweep.
        # A winner still belongs to the exact state before this search.
        assert explicit_aot and proposals is not None
        proposals = freeze_measurement_callbacks(proposals)

    def policy(flash: bool, functions: str) -> str:
        digest = _search_and_timing_policy_hash(
            autotuner, cute_flash_search_enabled=flash, explicit_aot=explicit_aot
        )
        # The full flash policy already names its accuracy check.
        if partition and not flash:
            digest = _hash_search_policy(f"{partition}\0{digest}".encode())
        if functions:
            digest = _hash_search_policy(f"{functions}\0{digest}".encode())
        if not explicit_aot and autotuner.settings.autotune_l2_flush_sweep:
            digest = _hash_search_policy(
                b"helion.l2_flush_sweep.v1\0" + digest.encode()
            )
        return digest

    winner = policy(cute_flash_search_enabled, callbacks)
    measurement = winner
    if explicit_aot and (cute_flash_search_enabled or callbacks != proposals):
        # Flash seeds can differ by shape. Compare proposals across shapes
        # by the ordinary accuracy, bank, filter and timing policies.
        assert proposals is not None
        measurement = policy(False, proposals)
    return _SearchPolicy(winner, measurement, replay_filter, bool(callbacks))


def _search_and_timing_policy_hash(
    autotuner: BaseSearch,
    *,
    cute_flash_search_enabled: bool,
    explicit_aot: bool = False,
    behind_prelude: bool = True,
) -> str:
    """Hash the effective clone, accuracy, search and timing policy.

    CuTe flash keys cover the full search policy. Other kernels also key an
    enabled AccuracyCheck independently of their bank and final-selection
    policies. Unknown/custom flash policies get a unique one-shot key. Clone
    semantics version ordinary one-bank keys across every backend and AOT mode.
    Every key of a search with rotating input banks also carries the bank
    timing version (``_BANK_TIMING_VERSION``).
    Explicit AOT artifacts use stable identifiers even for custom providers.
    Filters and timers partition those identifiers in ``_search_policy_hash``.
    """
    prelude = autotuner._benchmark_prelude if behind_prelude else None
    if prelude is not None and not explicit_aot:
        # Timed behind a prelude (``benchmark_prelude``): the winner is the
        # kernel's in that sequence, which the prelude's fingerprint names
        # (the kernels before it, at their configs, on its buffers) beside the
        # policy the search would have alone. A sequence of kernels tuned
        # each behind the one before it (``KernelSequence``), searched again
        # in another process whose earlier kernels found their winners in the
        # cache, finds this one there too. A prelude without a fingerprint is
        # neither read from the automatic cache nor written to it. (An
        # explicit AOT artifact keeps its stable identifier, as for the other
        # state this key cannot name.)
        fingerprint = prelude.fingerprint()
        if fingerprint is None:
            return _hash_search_policy(
                json.dumps(
                    _uncacheable_search_policy(autotuner), sort_keys=True
                ).encode()
            )
        alone = _search_and_timing_policy_hash(
            autotuner,
            cute_flash_search_enabled=cute_flash_search_enabled,
            behind_prelude=False,
        )
        if autotuner.settings.autotune_prelude_regime == "cycle":
            # (timed in back-to-back cycles of the work and the candidate,
            # another regime with winners of its own; a search in the
            # default regime keeps the key it had)
            fingerprint = f"cycle:{fingerprint}"
        return _hash_search_policy(
            f"helion.benchmark_prelude.v1:{fingerprint}:{alone}".encode()
        )
    banks = autotuner.settings.autotune_benchmark_input_banks
    resident_bank_policy = None
    if banks > 1:
        regimes = (_resolve_l2_flush_mode(None), final_selection_l2_flush_mode())
        if "off" in regimes:
            resident_bank_policy = {
                "input_banks": banks,
                "search_l2_flush_mode": regimes[0],
                "final_l2_flush_mode": regimes[1],
            }
    custom_provider = autotuner._benchmark_provider_cls is not LocalBenchmarkProvider
    if custom_provider:
        # AOT owns its explicit artifacts, but must not grant this search
        # permission to reuse an automatic winner (including late providers).
        autotuner._search_policy_cacheable = False
    if not explicit_aot and custom_provider:
        # Providers can change validation as well as timing. Reject them before
        # the non-flash legacy-key path, even if installed after construction.
        policy = None
    elif cute_flash_search_enabled:
        policy = autotuner.cache_policy()
    else:
        policy = None
        if isinstance(autotuner, PopulationBasedSearch):
            default = autotuner._final_selection_from_settings(autotuner.settings)
            if autotuner.final_selection != default:
                policy = {
                    "input_banks": banks,
                    "final_selection": autotuner.final_selection,
                }
        accuracy_check = keyable_accuracy_check(autotuner.settings)
        if accuracy_check is not None and autotuner.settings.autotune_accuracy_check:
            # Accuracy validation applies independently of bank count, timing
            # regime and an explicitly overridden final-selection policy.
            policy = {
                "schema": "accuracy_check_policy_v1",
                "autotune_baseline_accuracy_check_fn": accuracy_check.cache_policy(),
                "input_banks": banks,
                "search_policy": policy,
            }
        if policy is None:
            # Keep the existing bank/regime distinctions within the current
            # clone version for local, remote and AOT selection alike.
            if banks == 1:
                return _hash_search_policy(b"")
            if resident_bank_policy is not None:
                return _hash_search_policy(
                    json.dumps(resident_bank_policy, sort_keys=True).encode(), banks
                )
            return _hash_search_policy(
                f"helion.benchmark_input_banks.v1:{banks}".encode(), banks
            )

    if policy is None:
        if explicit_aot:
            policy = _explicit_aot_policy(autotuner)
        elif autotuner._benchmark_provider_cls is not LocalBenchmarkProvider:
            log.warning(
                "Autotune cache reuse is disabled for custom benchmark provider %s",
                getattr(
                    autotuner._benchmark_provider_cls,
                    "__qualname__",
                    type(autotuner._benchmark_provider_cls).__qualname__,
                ),
            )
        else:
            log.warning(
                "Autotune cache reuse is disabled for unsupported search policy %s",
                type(autotuner).__qualname__,
            )
        if not explicit_aot:
            policy = _uncacheable_search_policy(autotuner)
    if resident_bank_policy is not None:
        policy = {"search_policy": policy, "resident_banks": resident_bank_policy}
    try:
        canonical_policy = _search_policy_json_value(policy)
        encoded = json.dumps(
            canonical_policy,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        if not explicit_aot:
            log.warning("Autotune cache reuse is disabled: %s", error)
        encoded = json.dumps(
            _explicit_aot_policy(autotuner)
            if explicit_aot
            else _uncacheable_search_policy(autotuner),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    return _hash_search_policy(encoded, banks)


def get_helion_cache_dir() -> Path:
    """Return the root directory for all Helion caches."""
    if (user_path := os.environ.get("HELION_CACHE_DIR")) is not None:
        return Path(user_path)
    return Path(cache_dir()) / "helion"


def helion_triton_cache_dir(device_index: int) -> str:
    """Return per-device Triton cache directory under Helion's cache root."""
    return str(get_helion_cache_dir() / "triton" / str(device_index))


def helion_cute_cache_dir(device_index: int) -> str:
    """Return per-device CuTe DSL cache directory under Helion's cache root."""
    return str(get_helion_cache_dir() / "cute" / str(device_index))


@dataclasses.dataclass(frozen=True)
class SavedBestConfig:
    """A parsed cache entry from a .best_config file."""

    hardware: str
    specialization_key: str
    config: Config
    config_spec_hash: str
    flat_config: tuple[object, ...] | None
    cute_structural_policy: StructuralPolicy | None = None
    key_fields: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def to_mutable_flat_config(self) -> list[object]:
        """Return the stored flat_config as a mutable list."""
        assert self.flat_config is not None
        return list(self.flat_config)


def parse_cache_entry(raw: str) -> SavedBestConfig:
    """Parse a serialized .best_config JSON string into a SavedBestConfig.

    Raises:
        ValueError: if the payload is malformed or missing required fields.
    """
    try:
        data = json.loads(raw)
        fields = data["key"]["fields"]
        raw_flat = data.get("flat_config")
        if isinstance(raw_flat, str):
            flat_config: tuple[object, ...] | None = tuple(json.loads(raw_flat))
        elif raw_flat is not None:
            flat_config = tuple(raw_flat)
        else:
            flat_config = None
        return SavedBestConfig(
            hardware=fields.get("hardware", ""),
            specialization_key=fields.get("specialization_key", ""),
            config=Config.from_json(data["config"]),
            config_spec_hash=fields.get("config_spec_hash", ""),
            flat_config=flat_config,
            cute_structural_policy=(
                decode_structural_policy(data["cute_structural_policy"])
                if "cute_structural_policy" in data
                else None
            ),
            key_fields=fields,
        )
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"malformed cache entry: {e}") from e


def iter_cache_entries(
    cache_path: Path, *, max_scan: int | None = None, holding: str = ""
) -> Iterator[SavedBestConfig]:
    """Yield parsed cache entries from *cache_path*, newest first: of the
    ``max_scan`` newest files, those whose text holds ``holding``.

    Corrupt or unparsable files are skipped with a warning.
    """
    if not cache_path.exists():
        return

    files: list[tuple[float, Path]] = []
    for p in cache_path.glob("*.best_config"):
        # (another process may have removed the file)
        with contextlib.suppress(OSError):
            files.append((p.stat().st_mtime, p))
    files.sort(key=operator.itemgetter(0), reverse=True)

    for _, p in itertools.islice(files, max_scan):
        # (parse_cache_entry raises ValueError for all that a malformed text can be)
        try:
            if holding in (raw := p.read_text()):
                yield parse_cache_entry(raw)
        except (OSError, ValueError) as e:
            log.warning("Skipping corrupt cache file %s: %s", p.name, e)


# What a cache key says of the kernel. The rest of it says how it was searched.
_KERNEL_FIELDS = (
    "kernel_source_hash",
    "specialization_key",
    "extra_results",
    "extra_cache_key",
    "backend",
    "hardware",
)


def _within_limits(config: Config, search: BaseSearch) -> bool:
    """Whether ``config`` keeps to the limits that the user sets for ``search``.

    The source of a kernel can name a limit that it does not hold::

        chunk = hl.register_tunable("chunk", CHUNK)  # IntegerFragment(0, 3) before
        size = hl.register_block_size(LOW, HIGH)

    With ``CHUNK = IntegerFragment(1, 2)`` a winner with ``chunk=0`` is one of the
    same source.  It would win again, with a value that the user has ruled out.  Where
    a tunable does not list its values, no winner that names one is taken.

    The compiler can raise ``HIGH``: a matmul's block is 16 rows or more on Triton,
    also where the kernel asks for 8 at most.  (A block below ``LOW`` is raised to
    it: ``BlockSizeSpec._normalize``.)"""

    def admits(fragment: ConfigSpecFragment, value: object) -> bool:
        if type(fragment) is IntegerFragment and type(value) is int:
            return fragment.low <= value <= fragment.high
        values = fragment.search_values(limit=4096) or ()
        return any(_same_search_value(value, other) for other in values)

    spec = search.config_spec
    sizes = cast("Sequence[int]", config.get("block_sizes", ()))
    return (
        # (``flat`` is ruled out under ``autotune_force_persistent``, and a config of
        # the CuTe backend that ran as ``flat`` does not name its ``pid_type``)
        (
            config.pid_type in spec.allowed_pid_types
            or not spec.supports_config_key("pid_type")
        )
        and all(
            (bounds := block.registered_bounds) is None
            or size <= max(bounds[1], block.max_size)
            for block, size in zip(spec.block_sizes, sizes, strict=False)
        )
        and all(
            name not in config or admits(fragment, config[name])
            for name, fragment in spec.user_defined_tunables.items()
        )
        and (config.get("advanced_controls_file") or "")
        in ("", *(search.settings.autotune_search_acf or ()))
    )


class LocalAutotuneCache(AutotuneCacheBase):
    """
    This class implements the local autotune cache, storing the
    best config artifact on the local file system either by default
    on torch's cache directory, or at a user specified HELION_CACHE_DIR
    directory.
    It uses the LooseAutotuneCacheKey implementation for the cache key
    which takes into account device and source code properties, but does
    not account for library level code changes such as Triton, Helion or
    PyTorch. Use StrictLocalAutotuneCache to consider these properties.

    Direct construction of either built-in local cache uses uncached trial
    orchestration for bindings that require a fresh frontend trace, just like
    Cache[Search]. Custom subclasses retain their own constructor behavior.
    """

    def __new__(
        cls, *args: object, **kwargs: object
    ) -> LocalAutotuneCache | _UncachedAutotuneCache:
        if cls is LocalAutotuneCache or cls is StrictLocalAutotuneCache:
            autotuner = cast(
                "BaseSearch | None", args[0] if args else kwargs.get("autotuner")
            )
            if autotuner is not None and _requires_uncached_tuning(
                autotuner.kernel, autotuner.args
            ):
                return cast(
                    "Callable[..., _UncachedAutotuneCache]", _UncachedAutotuneCache
                )(*args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        autotuner: BaseSearch,
        *,
        autotuner_factory: Callable[[], BaseSearch] | None = None,
    ) -> None:
        super().__init__(autotuner, autotuner_factory=autotuner_factory)
        self.key = self._generate_key()

    def _generate_key(self) -> LooseAutotuneCacheKey:
        from .benchmark_provider import _MultiShapeAutotuneArgs

        multi_args = (
            self.args if isinstance(self.args, _MultiShapeAutotuneArgs) else None
        )
        if multi_args is None:
            with self.kernel._persistent_cache_key(self.args) as key:
                specialization_key = key.specialization_key
                extra_results = key.extra_results
                compiler_seed_results = key.compiler_seed_results
                dev = extract_device(self.args)
        else:
            specialization_key = multi_args.workload_key
            extra_results = ()
            compiler_seed_results = ()
            dev = multi_args.cases[0][0].env.device
        kernel_source = textwrap.dedent(inspect.getsource(self.kernel.kernel.fn))
        kernel_source_hash = hashlib.sha256(kernel_source.encode("utf-8")).hexdigest()

        assert dev is not None

        hardware = get_device_name(dev)
        runtime_name = None

        if (
            dev.type == "xpu"
            and getattr(torch, "xpu", None) is not None
            and torch.xpu.is_available()
        ):
            runtime_name = torch.xpu.get_device_properties(dev).driver_version
        elif dev.type == "cuda" and torch.cuda.is_available():
            if torch.version.cuda is not None:
                runtime_name = str(torch.version.cuda)
            elif torch.version.hip is not None:
                runtime_name = torch.version.hip
        elif dev.type == "mps":
            # Include OS version as Metal runtime is part of OS
            runtime_name = platform.mac_ver()[0] or "mps"
        elif dev.type == "tpu":
            hardware = "tpu"
            try:
                import torch_tpu  # type: ignore[import-not-found]

                runtime_name = getattr(torch_tpu, "__version__", "unknown")
            except ImportError:
                runtime_name = "unknown"
        elif dev.type == "cpu" and self.kernel.kernel.settings.backend == "pallas":
            hardware = "pallas_interpret"
            runtime_name = "interpret"
        elif dev.type == "mtia":
            hardware = hardware or "mtia"
            try:
                runtime_name = str(torch.mtia.get_device_properties(dev))
            except Exception:
                runtime_name = "unknown"

        assert hardware is not None and runtime_name is not None
        config_spec_hash = self.kernel.config_spec.cache_fingerprint_hash(
            advanced_controls_files=self.autotuner.settings.autotune_search_acf or None
        )
        search_policy_hash = _search_policy_hash(
            self.autotuner,
            cute_flash_search_enabled=bool(
                getattr(self.kernel.config_spec, "cute_flash_search_enabled", False)
            ),
        )
        return LooseAutotuneCacheKey(
            specialization_key=specialization_key,
            extra_results=extra_results,
            compiler_seed_results=compiler_seed_results,
            kernel_source_hash=kernel_source_hash,
            hardware=hardware,
            runtime_name=runtime_name,
            backend=self.kernel.env.backend.name,
            config_spec_hash=config_spec_hash,
            extra_cache_key=self.kernel.extra_cache_key(),
            best_of_k=self.autotuner.settings.autotune_best_of_k,
            search_policy_hash=search_policy_hash,
        )

    def _get_local_cache_path(self) -> Path:
        return get_helion_cache_dir() / f"{self.key.stable_hash()}.best_config"

    def get(self) -> Config | None:
        path = self._get_local_cache_path()
        try:
            data = json.loads(path.read_text())
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        self._validate_config_policy(data)
        try:
            return Config.from_json(data["config"])
        except Exception:
            return None

    def _validate_config_policy(self, data: dict[str, object]) -> None:
        policy = (
            decode_structural_policy(data["cute_structural_policy"])
            if "cute_structural_policy" in data
            else None
        )
        require_same_structural_policy(
            policy, bound_structural_policy(self.kernel), context="Cached config"
        )

    def _run_search(self, *, skip_cache: bool) -> Config:
        search = self.autotuner
        if (
            skip_cache
            or not isinstance(search, PopulationBasedSearch)
            or not search.starts_from_earlier_winners
            or not (winners := self._find_earlier_winners(search))
        ):
            return super()._run_search(skip_cache=skip_cache)
        search._earlier_winners = winners
        try:
            return super()._run_search(skip_cache=skip_cache)
        finally:
            search._earlier_winners = ()

    def _find_earlier_winners(self, search: PopulationBasedSearch) -> list[Config]:
        """What earlier searches returned for this kernel, newest first.

        In ``A; B`` the key of B names A too.  Once A is another kernel, or
        the compiler has another seed for B, B is no hit and is searched
        again, and its old winner is a config to start from.  One that this
        search cannot hold as it is, with an option that it has no place for
        say, is left out: that would start it from a config that never won."""
        limit = search.settings.autotune_best_available_max_configs
        # (the ranks of a process group can hold other caches)
        if limit <= 0 or self.kernel.env.process_group_name is not None:
            return []
        winners = ConfigSet()
        kernel = {name: self.key.field_text(name) for name in _KERNEL_FIELDS}
        for entry in iter_cache_entries(
            get_helion_cache_dir(), holding=self.key.kernel_source_hash
        ):
            options = dict(entry.config)
            if not options.get(file := "advanced_controls_file"):
                # A winner without a control file. In a search that lists some it has
                # to say so: its row would hold the first of them.
                options.pop(file, None)
                if search.settings.autotune_search_acf:
                    options[file] = ""
            config = Config.from_dict(options)
            if (
                kernel.items() <= entry.key_fields.items()
                and entry.cute_structural_policy == bound_structural_policy(self.kernel)
                and self._can_reuse(config)
                and not self._refused(config)
                and (row := search.config_gen.transfer_seed(config)) is not None
                and _config_key(config) <= _config_key(row[1])
                and _within_limits(config, search)
            ):
                winners.add(config)
                if len(winners) == limit:
                    break
        if winners:
            search.log(f"Found {len(winners)} earlier winner(s) of this kernel")
        return list(winners)

    def _put_unlaunched(self, config: Config, *, original: Config) -> None:
        # (So a ``put`` of a subclass must not launch, either.)
        self.put(config)

    def put(self, config: Config) -> None:
        path = self._get_local_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save both config and key for better debugging
        # Store key as dict for safer reconstruction (avoids eval)
        key_dict = {
            "type": type(self.key).__name__,
            "fields": {
                k: _field_text(v)
                for k, v in vars(self.key).items()
                if k != "search_policy_hash" or v
            },
        }

        data: dict[str, object] = {
            "config": config.to_json(),
            "key": key_dict,
        }
        if (policy := bound_structural_policy(self.kernel)) is not None:
            data["cute_structural_policy"] = policy.to_dict()

        config_gen = self.kernel.config_spec.create_config_generation(
            advanced_controls_files=self.autotuner.settings.autotune_search_acf or None
        )
        data["flat_config"] = json.dumps(config_gen.flatten(config))

        backend_cache_key = self.kernel.backend_cache_key(config)
        if backend_cache_key is not None:
            data["backend_cache_key"] = backend_cache_key

        # Atomic write
        tmp = path.parent / f"tmp.{uuid.uuid4()!s}"
        tmp.write_text(json.dumps(data, indent=2))
        os.rename(str(tmp), str(path))

    def _get_cache_info_message(self) -> str:
        cache_dir = self._get_local_cache_path().parent
        return f"Cache directory: {cache_dir}. To re-tune and update the cache, set HELION_FORCE_AUTOTUNE=1."

    def _get_cache_key(self) -> LooseAutotuneCacheKey:
        return self.key

    def _list_cache_entries(self) -> Sequence[tuple[str, LooseAutotuneCacheKey]]:
        """List all cache entries in the cache directory."""
        cache_dir = self._get_local_cache_path().parent
        if not cache_dir.exists():
            return []

        current_key_hash = self.key.stable_hash()
        entries: list[tuple[str, LooseAutotuneCacheKey]] = []
        for cache_file in cache_dir.glob("*.best_config"):
            try:
                data = json.loads(cache_file.read_text())
                file_hash = cache_file.stem

                if file_hash == current_key_hash:
                    continue

                key_data = data["key"]

                # Create a simple namespace object that has the same attributes
                # for comparison purposes (we don't need the full key object)
                class CachedKey:
                    def __init__(self, fields: dict[str, str]) -> None:
                        for name, value in fields.items():
                            setattr(self, name, value)

                cached_key = CachedKey(key_data["fields"])
                entries.append((cache_file.name, cached_key))  # type: ignore[arg-type]
            except Exception:
                pass

        return entries


class StrictLocalAutotuneCache(LocalAutotuneCache):
    """
    Stricter implementation of the local autotune cache, which takes into
    account library level code changes such as Triton, Helion or PyTorch.
    """

    def _generate_key(self) -> StrictAutotuneCacheKey:
        loose_key = super()._generate_key()
        return StrictAutotuneCacheKey(**vars(loose_key))


def stable_autotune_hash(autotuner: BaseSearch) -> str | None:
    """Return the autotuner's stable local-cache hash for this run.

    This is the same hash used as the ``.best_config`` cache filename stem, so
    artifacts keyed by it line up with the cache entry and differ per
    kernel/shape. Best-effort: returns ``None`` if the kernel is not cacheable
    or the key can't be built, so callers must tolerate ``None``.
    """
    try:
        if not autotuner.kernel.is_cacheable():
            return None
        cache = LocalAutotuneCache(autotuner)
        if isinstance(cache, _UncachedAutotuneCache):
            return None
        return cache._generate_key().stable_hash()
    except Exception:
        log.debug("Could not compute autotune cache hash", exc_info=True)
        return None
