"""Target facts: the device model behind the CuTe planners' budget probes (analysis).

The facts about the compile target are answered by probes:
``helion._compat.target_device_capability`` (read through its module by the
CuTe search surface, and also bound by name in ``helion.runtime.kernel`` and
``helion._compiler.compile_environment``; ``patch_target_facts`` patches all
three), ``helion.runtime.get_num_sm`` and
the direct configuration probe ``helion.autotuner.config_spec.device_num_sm``,
``cute.tcgen05.search_plan._cuda_num_sms_or_zero`` (the wave-quantization
gate's raw SM count), the per-CTA SMEM probes of this module
(:func:`per_cta_smem_capacity_bytes` and the two budgets derived from it),
``thread_budget.shared_memory_budget_bytes`` (the reductions' budget, which
reads that capacity for a kernel on no CUDA device) and
``helion._hardware.get_hardware_info``.  :class:`TargetFacts` is the one
record of those answers.  :meth:`TargetFacts.for_device` resolves them lazily
through the same probe seams (so a test patching a probe sees the patched
value here as well), and ``helion._testing.patch_target_facts`` installs one
record at every seam at once; the ``B200`` / ``GB300`` constants are the CPU
test models the suite's fixtures pin (the other models at the end of this
module stand for devices of other capabilities).

Production readers call the probes through their modules
(``target_facts.per_cta_smem_capacity_bytes(device)``, never a bound name),
which is what keeps a patch at the seam visible to every reader; migrating
them to a per-compile ``TargetFacts`` is the follow-up once the fixtures are
consolidated.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import TYPE_CHECKING

import torch

from ... import exc
from ..._hardware import HardwareInfo
from .tcgen05_constants import SM100_SMEM_PER_BLOCK_OPTIN_BYTES
from .tcgen05_constants import TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN
from .tcgen05_constants import TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES

if TYPE_CHECKING:
    from collections.abc import Iterable


def validate_grid_yz(counts: Iterable[int | None]) -> None:
    """Reject a known physical Y or Z dimension CUDA cannot launch."""
    if any(count is not None and count > 65_535 for count in counts):
        raise exc.InvalidConfig("CUDA grid dimensions Y and Z cannot exceed 65535")


# L2 capacity when the device cannot be queried (CPU code generation,
# mocked devices): a conservative value below every current data-center part.
FALLBACK_L2_BYTES = 64 << 20


def l2_bytes(device: torch.device | None) -> int:
    """The bytes of the L2 cache of ``device``."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return FALLBACK_L2_BYTES
    props = torch.cuda.get_device_properties(device)
    return int(getattr(props, "L2_cache_size", 0)) or FALLBACK_L2_BYTES


def fp64_is_slow(device: torch.device | None) -> bool:
    """Whether ``device`` has few units for fp64: CUDA gives the ratio between its speeds in
    fp32 and fp64, which is 2 on an H100 and a B200, and 64 on a GB300. True where it cannot
    be asked."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return True
    driver = importlib.import_module("cuda.bindings.driver")
    name = "CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO"
    status, ratio = driver.cuDeviceGetAttribute(
        getattr(driver.CUdevice_attribute, name), device.index or 0
    )
    return status != driver.CUresult.CUDA_SUCCESS or ratio > 4


def per_cta_smem_capacity_bytes(device: torch.device) -> int:
    """The opt-in dynamic shared memory one CTA of ``device`` may request
    (bytes); 0 off CUDA.  The tcgen05 planners' capacity, and the probe the
    device-model fixtures patch (the two budgets below read it through this
    module, so a patched capacity reprices them as well; a nonzero one also
    answers the reductions' ``thread_budget.shared_memory_budget_bytes`` for
    a kernel on no CUDA device)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    props = torch.cuda.get_device_properties(device)
    optin_shared = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    return max(props.shared_memory_per_block, optin_shared)


def per_cta_smem_budget_bytes(device: torch.device) -> int:
    """The capacity less the fixed AB-gate reservation (never negative)."""
    device_cap = per_cta_smem_capacity_bytes(device)
    return max(0, device_cap - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES)


def per_cta_ab_smem_budget_bytes(device: torch.device) -> int:
    """The 3-stage AB pipeline's budget: the capacity less the reservation,
    or 0 on a device below the pipeline's minimum opt-in capacity."""
    device_cap = per_cta_smem_capacity_bytes(device)
    if device_cap < TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN:
        return 0
    # Keep a fixed headroom reservation: CuTe's raw opt-in limit does not
    # include every barrier/runtime byte the 3-stage AB pipeline needs.
    return device_cap - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES


@dataclasses.dataclass(frozen=True)
class TargetFacts:
    """The per-device facts the CuTe search surface and emitters read.

    ``None`` means "not modelled": ``patch_target_facts`` leaves that probe
    alone and production derives it the usual way (a modelled
    ``smem_capacity_bytes`` with ``smem_budget_bytes=None`` yields the
    production budget, capacity minus the 28 KiB AB reserve).
    """

    capability: tuple[int, int] | None = None
    num_sm: int | None = None
    # The raw SM count ``_cuda_num_sms_or_zero`` reports to the cluster_m=2
    # wave-quantization gate (0 keeps that search live on any host).
    matmul_num_sm: int | None = None
    smem_capacity_bytes: int | None = None
    smem_budget_bytes: int | None = None
    # ``thread_budget.shared_memory_budget_bytes`` (the device's
    # opt-in SMEM, read by the strided/grouped reductions).  When it is not
    # modelled, a kernel on no CUDA device takes ``smem_capacity_bytes``
    # where that is modelled above 0 (under a capacity of 0 it is as without
    # a model); a kernel on a CUDA device keeps that device's.
    reduction_smem_budget_bytes: int | None = None
    hardware_name: str | None = None
    runtime_version: str = "13.0"
    is_hip: bool | None = None

    @property
    def compute_capability(self) -> str | None:
        """``sm100``-style name of :attr:`capability`."""
        if self.capability is None:
            return None
        major, minor = self.capability
        return f"sm{major}{minor}"

    def hardware_info(self) -> HardwareInfo:
        """The ``get_hardware_info`` record of this target."""
        assert self.hardware_name is not None and self.capability is not None
        compute_capability = self.compute_capability
        assert compute_capability is not None
        return HardwareInfo(
            device_kind="cuda",
            hardware_name=self.hardware_name,
            runtime_version=self.runtime_version,
            compute_capability=compute_capability,
        )

    @classmethod
    def for_device(cls, device: torch.device) -> TargetFacts:
        """Resolve the facts of ``device`` through the production probes.

        Every probe is looked up through its module at call time, so the
        patches tests install at those seams are honored.
        """
        from ... import _compat
        from ... import _hardware
        from ... import runtime
        from . import thread_budget
        from .tcgen05 import search_plan

        capability = _compat.target_device_capability(device)
        info = _hardware.get_hardware_info(device) if device.type == "cuda" else None
        return cls(
            capability=capability,
            num_sm=runtime.get_num_sm(device) if device.type == "cuda" else None,
            matmul_num_sm=search_plan._cuda_num_sms_or_zero(device),
            smem_capacity_bytes=per_cta_smem_capacity_bytes(device),
            smem_budget_bytes=per_cta_smem_budget_bytes(device),
            reduction_smem_budget_bytes=(
                thread_budget.shared_memory_budget_bytes(device)
                if device.type == "cuda"
                else None
            ),
            hardware_name=None if info is None else info.hardware_name,
            runtime_version="13.0" if info is None else info.runtime_version,
            is_hip=_compat.is_hip(),
        )


# The static ``cute.arch.alloc_smem`` allocations libNVVM compiles below
# sm_90.  The DSL opts every kernel in to the device's per-block maximum
# (``max_dynamic_shared_size_bytes``), and libNVVM compiles a kernel's static
# allocations up to 48 KiB on sm_8x and up to the per-block opt-in maximum
# from sm_90 (232448 bytes on sm_90, sm_100 and sm_103, 101376 on sm_120),
# failing past them ("NVVM backend compilation failed").  A hardware and
# toolchain limit, which ``max_smem_per_block`` checks kernels against.
SM8X_STATIC_SMEM_LIMIT_BYTES = 48 * 1024
# The opt-in maximum per block of the sm_90 / sm_100 parts (227 KiB) and of
# the sm_120 parts (99 KiB), for a target whose device cannot be queried (a
# CPU bind, an offline ``CUTE_DSL_ARCH`` compile).
DEFAULT_MAX_SMEM_PER_BLOCK = SM100_SMEM_PER_BLOCK_OPTIN_BYTES
SM12X_MAX_SMEM_PER_BLOCK = 101376


def widest_packet_bytes(capability: tuple[int, int] | None) -> int:
    """The bytes of the widest packet one vector load or store moves on a
    device of ``capability``: 32 from sm_100 on, 16 before (or when the
    capability is unknown)."""
    return 32 if capability is not None and capability >= (10, 0) else 16


# The dtypes whose elements a component packet stores
# (``emitters.lane_packets.CuteComponentGroup``).  Like the width limit
# above, the lowering's proof (``memory_ops._cute_component_store_ctx``) and
# the seeds that plant its thread layout
# (``CutePointwiseVecHeuristic._component_packet_seeds``) read it here, so
# the two cannot drift apart.
COMPONENT_PACKET_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def static_smem_limit(capability: tuple[int, int] | None) -> int | None:
    """The cap libNVVM puts on a kernel of ``capability``'s static shared
    memory (bytes) below the per-block maximum: 48 KiB below sm_90, none
    from sm_90 (or when the capability is unknown)."""
    if capability is not None and capability < (9, 0):
        return SM8X_STATIC_SMEM_LIMIT_BYTES
    return None


def max_smem_per_block(device: torch.device, capability: tuple[int, int] | None) -> int:
    """The shared memory one block of ``device`` may allocate the way the DSL
    allocates it, statically: the opt-in capacity
    (``per_cta_smem_capacity_bytes``, the seam the device models patch; when
    it cannot be queried, the maximum of ``capability``'s parts, or of the
    sm_90 / sm_100 ones when that is unknown), and no more than the static
    allocations libNVVM compiles for ``capability`` (``static_smem_limit``:
    48 KiB below sm_90)."""
    capacity = per_cta_smem_capacity_bytes(device) or (
        SM12X_MAX_SMEM_PER_BLOCK
        if capability is not None and capability[0] == 12
        else DEFAULT_MAX_SMEM_PER_BLOCK
    )
    limit = static_smem_limit(capability)
    return capacity if limit is None else min(capacity, limit)


# The static ``cute.arch.alloc_smem`` budget of the planners that size a
# shared-memory exchange or staging buffer at compile time (``hl.split``
# exchanges, the ``cp.async`` state ring, the row-resident and
# row-matrix-transport stagings): the sm_8x static limit on every target.
# From sm_90 it is a conservative cap that leaves the rest of the block's
# maximum to the kernel's other allocations, which these planners do not
# count (``smem_footprint`` checks the kernel's total against the maximum).
_STATIC_SMEM_BUDGET_BYTES = SM8X_STATIC_SMEM_LIMIT_BYTES


def static_smem_budget() -> int:
    """The static shared-memory budget (bytes) of a planner: the sm_8x
    static limit on every target (the comment above), so the budget takes
    no target; a per-capability value belongs here when a planner needs more
    on sm_90+, and leaves the libNVVM limit (``static_smem_limit``) alone."""
    return _STATIC_SMEM_BUDGET_BYTES


# The 4-CTA clusters a device co-schedules, one CTA per SM, by capability and
# SM count. A cluster lives inside one GPC, and floorsweeping leaves the GPCs
# uneven TPC counts, so a device holds fewer than a quarter of its SMs; the
# launcher asks the driver (``helion.runtime.cute.occupancy``), the planners
# read this model. cuOccupancyMaxActiveClusters reported 46 such clusters
# on the 212-SM SM107.
FOUR_CTA_CLUSTERS: dict[tuple[tuple[int, int], int], int] = {
    ((10, 0), 148): 33,
    ((10, 3), 152): 36,
    ((10, 7), 212): 46,
}

# Co-resident cluster counts for larger clusters (8 and 16 one-CTA-per-SM CTAs)
# by capability and SM count. Measured via ``cuOccupancyMaxActiveClusters`` on
# the 148-SM B200 and 152-SM GB200/GB300 (``helion.runtime.cute.occupancy``):
# seven full GPCs hold 2 eight-CTA clusters or 1 sixteen-CTA cluster each, and
# the eighth floorswept GPC holds 1 eight-CTA cluster and 0 sixteen-CTA ones.
# The same driver query on the 212-SM SM107 reported 22 eight-CTA clusters
# and 8 sixteen-CTA clusters.
EIGHT_CTA_CLUSTERS: dict[tuple[tuple[int, int], int], int] = {
    ((10, 0), 148): 15,
    ((10, 0), 152): 15,
    ((10, 3), 152): 15,
    ((10, 7), 212): 22,
}
SIXTEEN_CTA_CLUSTERS: dict[tuple[tuple[int, int], int], int] = {
    ((10, 0), 148): 7,
    ((10, 0), 152): 7,
    ((10, 3), 152): 7,
    ((10, 7), 212): 8,
}


def resident_four_cta_clusters(
    capability: tuple[int, int] | None, num_sm: int, reserved_sms: int = 0
) -> int:
    """The 4-CTA clusters a persistent grid holds at once on the device of
    ``capability`` whose ``num_sm`` SMs are left after ``reserved_sms``
    (``FOUR_CTA_CLUSTERS``). Unmodelled devices use B200's ratio of 33
    clusters to 148 SMs. Cap the estimate at a quarter of the SMs left,
    as ``get_max_active_clusters(device, 4, reserved_sms=...)`` does. A device
    whose floorsweeping holds fewer runs the surplus clusters as a later
    wave: slower, never wrong."""
    total = num_sm + reserved_sms
    modelled = total * 33 // 148
    if capability is not None:
        modelled = FOUR_CTA_CLUSTERS.get((capability, total), modelled)
    return min(modelled, num_sm // 4)


def resident_clusters(
    capability: tuple[int, int] | None,
    num_sm: int,
    cluster_size: int,
    reserved_sms: int = 0,
) -> int:
    """Co-resident ``cluster_size``-CTA clusters (one CTA per SM) on the device
    of ``capability`` with ``num_sm`` SMs left after ``reserved_sms``.

    Pairs (``cluster_size <= 2``) pack into TPCs without GPC loss
    (``num_sm // cluster_size``). Larger clusters (4, 8, 16) live inside one
    GPC and lose slots to floorsweeping: on a 152-SM Blackwell die, 16 clusters
    of 8 CTAs (128 CTAs) exceed ``EIGHT_CTA_CLUSTERS`` (15) by one cluster and
    spill that cluster into a second hardware wave (~1.8x slower).
    """
    assert cluster_size >= 1
    if cluster_size <= 2:
        return num_sm // cluster_size
    if cluster_size == 4:
        return resident_four_cta_clusters(capability, num_sm, reserved_sms)
    total = num_sm + reserved_sms
    if cluster_size == 8:
        modelled = total * 15 // 148
        if capability is not None:
            modelled = EIGHT_CTA_CLUSTERS.get((capability, total), modelled)
        return min(modelled, num_sm // 8)
    if cluster_size == 16:
        modelled = total * 7 // 148
        if capability is not None:
            modelled = SIXTEEN_CTA_CLUSTERS.get((capability, total), modelled)
        return min(modelled, num_sm // 16)
    return num_sm // cluster_size


# The CPU test models.  ``B200`` is what ``test/_cute_binding.py`` /
# ``test/cute_population_contracts.py`` pin: capability (10, 0), 148 SMs, the
# 227 KiB opt-in SMEM as the tcgen05 capacity (the budget derives from it in
# production), no HIP.  ``GB300`` is the sm103 sibling with 152 SMs.
B200 = TargetFacts(
    capability=(10, 0),
    num_sm=148,
    smem_capacity_bytes=232448,
    hardware_name="NVIDIA B200",
    is_hip=False,
)
GB300 = TargetFacts(
    capability=(10, 3),
    num_sm=152,
    smem_capacity_bytes=232448,
    hardware_name="NVIDIA GB300",
    is_hip=False,
)
# The SM120 model of the SM120 plans' CPU tests (``helion._testing.cute_sm120``): an RTX 5090, capability (12, 0),
# 170 SMs and 99 KiB of opt-in SMEM per CTA.
RTX5090 = TargetFacts(
    capability=(12, 0),
    num_sm=170,
    smem_capacity_bytes=SM12X_MAX_SMEM_PER_BLOCK,
    hardware_name="NVIDIA GeForce RTX 5090",
    is_hip=False,
)
# Models of data-center GPUs without tensor memory (tcgen05 is admitted at
# capability major 10 only), for CPU tests of what the planners give such a
# device: an H100 SXM, capability (9, 0), 132 SMs and the same 227 KiB of
# opt-in SMEM per CTA as the B200; an A100 SXM4, capability (8, 0), 108 SMs
# and 163 KiB.
H100 = TargetFacts(
    capability=(9, 0),
    num_sm=132,
    smem_capacity_bytes=232448,
    hardware_name="NVIDIA H100 80GB HBM3",
    is_hip=False,
)
A100 = TargetFacts(
    capability=(8, 0),
    num_sm=108,
    smem_capacity_bytes=166912,
    hardware_name="NVIDIA A100-SXM4-80GB",
    is_hip=False,
)
