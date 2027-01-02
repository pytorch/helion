from __future__ import annotations

import contextlib
from dataclasses import dataclass
import inspect
import os
import random
from typing import Callable
from typing import Generator
from typing import TypeVar

import torch
from torch import Tensor
from torch._C._distributed_c10d import _SymmetricMemory
from torch._dynamo.utils import warn_once
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.utils._pytree import tree_leaves

import helion
from helion import exc
from helion._process_state import keep_synced_seed
from helion._process_state import random_here
from helion._process_state import synced_seed_here

T = TypeVar("T")

_UNDETECTED_SYMM_MEM_WARNING = (
    "torch.distributed is initialized and this PyTorch has no "
    "torch.distributed._symmetric_memory.is_symm_mem_tensor: without a process "
    "group Helion cannot tell a symmetric-memory tensor from an ordinary one "
    "and takes every tensor as ordinary. A symmetric-memory argument is then "
    "copied into ordinary memory where arguments are copied without a group: "
    "by the autotuning search of a callable that is not a Helion kernel, and "
    "for the inputs that autotune_handoff saves."
)


def _resolve_process_group(name: str) -> dist.ProcessGroup:
    for pg, pg_name in dist.distributed_c10d._world.pg_names.items():
        if pg_name == name:
            return pg
    raise ValueError(f"No process group with name {name!r}")


def all_gather_object(obj: T, process_group_name: str | None = None) -> list[T]:
    if not dist.is_initialized() or process_group_name is None:
        return [obj]

    group = _resolve_process_group(process_group_name)
    object_list = [None] * dist.get_world_size(group)
    # pyrefly: ignore[bad-argument-type]
    dist.all_gather_object(object_list, obj, group=group)
    return object_list  # pyrefly: ignore


def all_ranks_agree(flag: bool, process_group_name: str | None = None) -> bool:
    """Whether ``flag`` holds on every rank of the group (one rank: ``flag``)."""
    return all(all_gather_object(flag, process_group_name))


def sync_object(obj: T, process_group_name: str | None = None) -> T:
    r"""
    Synchronize the number of repeations across all ranks.
    """
    if not dist.is_initialized() or process_group_name is None:
        return obj

    group = _resolve_process_group(process_group_name)
    object_list = [obj]
    # use the value from group rank 0
    src = dist.get_global_rank(group, 0)
    dist.broadcast_object_list(object_list, src, group=group)
    return object_list[0]


def max_num_blocks_for_symm_mem() -> int:
    """
    Return the max number of blocks allowed due to the restriction of
    signal pad size in symm memory.
    """
    assert dist.is_initialized()
    signal_pad_size = _SymmetricMemory.signal_pad_size
    return signal_pad_size // torch.int32.itemsize // dist.get_world_size()


def is_master_rank() -> bool:
    """
    Either return True for rank 0 in a distributed workload or
    always return true for non-distributed workload.
    """
    return not dist.is_initialized() or dist.get_rank() == 0


def is_symm_mem_tensor(t: Tensor, process_group_name: str | None = None) -> bool:
    if not isinstance(t, Tensor) or not dist.is_initialized():
        return False

    if hasattr(symm_mem, "is_symm_mem_tensor"):
        return symm_mem.is_symm_mem_tensor(t)

    # A PyTorch without that API tells a symmetric-memory tensor only by a
    # rendezvous with its process group, which is a collective operation. A
    # caller without a group has none to ask (a user callable under the
    # external autotuner, the handoff pipeline's copies of its inputs; a
    # Helion kernel always resolves a group on such a PyTorch where
    # torch.distributed is initialized, ``kernel_uses_symm_mem``), and the
    # world group cannot be asked for it: the other ranks need not be in this
    # call. Its tensors are taken as ordinary ones. That is wrong for a
    # symmetric-memory tensor, which is then copied as an ordinary one, where
    # a PyTorch with the API fails the copy for want of the group
    # (``_clone_symm_mem_tensor``); nothing here can tell which tensor it has,
    # so the first such answer of a process warns.
    if process_group_name is None:
        warn_once(_UNDETECTED_SYMM_MEM_WARNING)
        return False
    try:
        hdl = symm_mem.rendezvous(
            t,
            group=process_group_name,  # pyrefly: ignore[bad-argument-type]
        )
        return hdl is not None
    except RuntimeError:
        # PyTorch right now throws a RuntimeError if the tensor passed
        # to rendezvious is not from symm-mem
        return False


def kernel_uses_symm_mem(
    args: tuple[object, ...],
    *,
    dist_initialized: bool | None = None,
) -> bool:
    """Return True if this is a distributed kernel operating on symmetric memory.

    Helion's distributed-only compilation behavior (persistent-only PID types,
    signal-pad SM-count limits, and process-group resolution) is only needed for
    kernels that actually use symmetric-memory tensors. Gating on this instead of
    ``dist.is_initialized()`` avoids penalizing and warning on ordinary kernels
    that merely run inside a process where torch.distributed happens to be
    initialized (e.g. vLLM). See GitHub issue #3024.
    """
    if dist_initialized is None:
        dist_initialized = dist.is_initialized()
    if not dist_initialized:
        return False
    if not hasattr(symm_mem, "is_symm_mem_tensor"):
        # Older PyTorch cannot cheaply detect symmetric-memory tensors without a
        # process group, so fall back to the previous conservative behavior.
        return True
    # Flatten containers (list/tuple/dict) so symmetric-memory tensors passed
    # nested inside an argument are still detected.
    return any(
        isinstance(leaf, Tensor) and symm_mem.is_symm_mem_tensor(leaf)
        for leaf in tree_leaves(args)
    )


def get_signal_pad_ptrs_dev(t: Tensor, process_group_name: str | None = None) -> int:
    assert dist.is_initialized()
    assert process_group_name is not None
    hdl = symm_mem.rendezvous(
        t,
        group=process_group_name,  # pyrefly: ignore[bad-argument-type]
    )
    return hdl.signal_pad_ptrs_dev


def check_config_consistancy(
    config: helion.Config,
    print_config: bool = False,
    process_group_name: str | None = None,
) -> None:
    """
    Check the consistency of configs across ranks.
    """
    if (
        os.getenv("HELION_DIST_CHECK_CONFIG_CONSISTANCY") != "1"
        or not dist.is_initialized()
        or process_group_name is None
    ):
        return

    group = _resolve_process_group(process_group_name)
    all_configs = [None] * dist.get_world_size(group)
    # pyrefly: ignore[bad-argument-type]
    dist.all_gather_object(all_configs, config, group=group)
    if dist.get_rank() == 0:
        # do the check on rank 0
        if all_configs != all_configs[:1] * len(all_configs):
            if print_config:
                for idx, c in enumerate(all_configs):
                    print("FAIL", idx, c)
            raise exc.InconsistantConfigsAcrossRanks
        if print_config:
            for idx, c in enumerate(all_configs):
                print("PASS", idx, c)


def print_with_rank(*args: object, **kwargs: object) -> None:
    if dist.is_initialized():
        print(f"Rank{dist.get_rank()}: ", end="")
    print(*args, **kwargs)  # pyrefly: ignore[no-matching-overload]


@dataclass
class SeedEnsemble:
    torch_seed: int
    py_random_seed: int

    @staticmethod
    def get_seeds() -> SeedEnsemble:
        """
        There is no way to get current seed in PyTorch. We can only get
        the initial seed.

        This method instead re-initialize the seed by incrementing the
        initial seed by 1, in a search the last seed of that search
        """
        seed = SeedEnsemble._seed_after(1)
        return SeedEnsemble(seed, seed)

    @staticmethod
    def _seed_after(steps: int) -> int:
        """Behind that of PyTorch, or behind the last one of the search that this thread
        runs: another search can have set that of PyTorch since."""
        seed = synced_seed_here()
        last = torch.initial_seed() if seed is None else seed
        return (last + steps) % 2**64  # (PyTorch takes no larger one.)

    @staticmethod
    def set_seeds(seeds: SeedEnsemble) -> None:
        torch.manual_seed(seeds.torch_seed)
        random.seed(seeds.py_random_seed)
        random_here.seed(seeds.py_random_seed)
        keep_synced_seed(seeds.torch_seed)

    @classmethod
    def update_seeds_with_rank(cls) -> None:
        seed = cls._seed_after(1 + dist.get_rank())
        cls.set_seeds(SeedEnsemble(seed, seed))


@contextlib.contextmanager
def sync_seed(
    need_diverse_seeds_after: bool = True, process_group_name: str | None = None
) -> Generator[None, None, None]:
    """
    Sync seeds across ranks.

    If need_diverse_seeds_after is True, we make sure different
    ranks have different seeds after the call. This ensures different
    rank can generate independent random tensors.
    """
    if not dist.is_initialized() or process_group_name is None:
        yield
        return

    seeds = sync_object(SeedEnsemble.get_seeds(), process_group_name=process_group_name)

    try:
        SeedEnsemble.set_seeds(seeds)
        yield
    finally:
        if need_diverse_seeds_after:
            SeedEnsemble.update_seeds_with_rank()


def _is_process_group_name(annotation: object) -> bool:
    """Whether a parameter annotation is ``hl.ProcessGroupName``: the class, or
    a string naming it in any dotted form (``from __future__ import
    annotations``)."""
    from .language.constexpr import ProcessGroupName

    return annotation is ProcessGroupName or (
        isinstance(annotation, str)
        and annotation.rpartition(".")[2] == "ProcessGroupName"
    )


def kernel_declares_process_group(fn: Callable) -> bool:
    """True if the kernel has an ``hl.ProcessGroupName``-annotated argument, an
    explicit declaration that it is a distributed kernel."""
    return any(
        _is_process_group_name(param.annotation)
        for param in inspect.signature(fn).parameters.values()
    )


def _find_process_group_name(
    fn: Callable, args: tuple[object, ...], is_distributed: bool = False
) -> str | None:
    from helion._compiler.compile_environment import warning
    from helion.exc import ProcessGroupNameNotFound

    if not dist.is_initialized():
        return None

    signature = inspect.signature(fn)
    for param, arg in zip(signature.parameters.values(), args, strict=True):
        if _is_process_group_name(param.annotation):
            assert isinstance(arg, str), f"{type(arg)}"
            return arg

    # Only distributed kernels need a process group. Ordinary kernels must not
    # resolve one or warn about a missing hl.ProcessGroupName annotation.
    if not is_distributed:
        return None

    warning(ProcessGroupNameNotFound)
    assert dist.group.WORLD is not None
    return dist.group.WORLD.group_name


def _clone_symm_mem_tensor(
    t: torch.Tensor,
    process_group_name: str | None,
    *,
    before_rendezvous: Callable[[], None] | None = None,
) -> torch.Tensor:
    assert t.is_contiguous(), "Only support cloning contiguous symm mem tensor for now"
    new_tensor = symm_mem.empty(
        *t.shape,
        dtype=t.dtype,
        device=t.device,
    )
    new_tensor.copy_(t)
    if before_rendezvous is not None:
        before_rendezvous()
    # rendezvous so we don't count the time in benchmarking
    assert process_group_name is not None
    # pyrefly: ignore[bad-argument-type]
    symm_mem.rendezvous(new_tensor, process_group_name)
    return new_tensor
