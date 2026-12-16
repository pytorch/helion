"""Does a kernel touch memory outside one of its tensors?

A read outside a tensor is silent while the memory there is mapped and an
illegal memory access (Xid 31, a dead CUDA context) when it is not, which
depends on what the allocator did before. ``tensor_at_block_end`` makes the
question deterministic and fault-free. The tensor lives in CUDA managed
memory that is resident on the CPU, and its last byte is the last byte of a
2 MiB UVM block. A GPU access to a managed page migrates the page, which
removes its CPU mapping, so ``/proc/self/pagemap`` afterwards names the pages
that left the CPU (an entry with neither the present nor the swapped bit
set; a page that the kernel paged out stays the CPU's,
``cpu_resident_pages``); UVM's own read-ahead stays inside the faulting
block, so a page gone from another block than the tensor's own shows that
the kernel touched that block. Whole blocks of the same
allocation lie on both sides, the margins (``margin_blocks`` of them behind
the tensor's end and as many in front of its first block): the stray access
migrates a page instead of faulting, whether or not the kernel is correct.

A page that left a margin shows a device access to that margin, whatever else
the observation shows: a caller fails on it first
(``PageTouches.require_inside`` does). Everything a count of zero relies on
is checked, and reported as a skip rather than a pass: the driver bindings,
a device that shares managed memory with the CPU (the driver's
``CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS``: only there does a page
migrate when the device touches it), the managed allocation, a readable
pagemap, the CPU residency before a launch, and
(``PageTouches.observable``) that the kernel's own reads of the tensor did
migrate its pages and that a device read in each margin, which ``touches``
makes once its counts are taken, shows on its side (``front_seen``,
``behind_seen``).

What a clean observation says is less than what a kernel that survives beside
unmapped memory says, in three ways:

* Unmapped memory faults on every access. A touch is seen here only where UVM
  answers the access by taking the page from the CPU; the checks behind
  ``observable`` hold that premise for the tensor's pages and for one page of
  each margin, at each observation.
* The kernel reads managed memory, not an allocation of the ordinary kind.
  The addresses its loads request are the same (those of a TensorMap are the
  descriptor's); when the pages arrive is not.
* It watches as far as the margins reach, in pages of the host. Where the
  watching starts is exact: behind the tensor at its end, and in front at the
  edge of its first block. That edge is the tensor's begin only for a tensor
  of whole blocks; in front of any other, the pages of its first block belong
  to neither side, because UVM's read-ahead may take them.

In return a kernel that reads behind its tensor's end, or in front of its
tensor's first block, is reported, with the side and how far pages were seen
to leave, where unmapped memory would end its process and cost a driver
fault. The counts and the reaches say how far migration was observed, on both
sides. Where the probe watches, that is no less than how far the kernel
asked: once a stray access faults in a margin's block, UVM may read ahead
within that block. What a kernel asks of the pages of the tensor's first
block that lie in front of a smaller tensor, no count and no reach says.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import dataclasses
import importlib
import mmap
from typing import TYPE_CHECKING
from unittest import SkipTest

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

# The host's page: one entry of ``/proc/self/pagemap``, and what UVM migrates.
# 4 KiB on x86-64; an arm64 kernel may be built for 64 KiB.
PAGE_BYTES = mmap.PAGESIZE
# UVM manages, and reads ahead within, 2 MiB blocks of virtual addresses.
UVM_BLOCK_BYTES = 2 << 20
# Whole blocks are whole pages.
assert UVM_BLOCK_BYTES % PAGE_BYTES == 0
# Two bits of a pagemap entry: the page is mapped, and the entry is a swap
# entry (Documentation/admin-guide/mm/pagemap.rst: "page present", "page
# swapped").
_PAGEMAP_PRESENT = np.uint64(1 << 63)
_PAGEMAP_SWAPPED = np.uint64(1 << 62)
_BITS = {size: np.dtype(f"<i{size}") for size in (1, 2, 4, 8)}


def cpu_resident_pages(address: int, size: int) -> np.ndarray:
    """Which pages of ``size`` bytes at ``address`` the CPU holds: mapped, or
    out of the page table in the kernel's keeping.

    The kernel marks as swapped each page-table entry that is neither mapped
    nor clear: a page that reclaim paged out to swap under memory pressure,
    or one that is moving between the host's own frames (compaction migrates
    pages at any time). Such a page went to no device; counted as gone, a
    loaded host's reclaim would read as a kernel's touch. A managed page that
    a device takes has neither the present nor the swapped bit set (other
    bits, such as soft-dirty, may be): the UVM driver removes the CPU's
    mapping of the page. (HMM's device-private entries, which a device
    holds, are swap entries too; they belong to system memory that HMM
    migrates, not to a managed allocation.)

    One flag a page; the range starts and ends on pages of the host. Raises
    ``unittest.SkipTest`` when ``/proc/self/pagemap`` does not say.
    """
    pages = size // PAGE_BYTES
    try:
        with open("/proc/self/pagemap", "rb") as pagemap:
            pagemap.seek(address // PAGE_BYTES * 8)
            entries = np.frombuffer(pagemap.read(pages * 8), dtype=np.uint64)
    except OSError as error:
        raise SkipTest(f"cannot read /proc/self/pagemap: {error}") from error
    if len(entries) != pages:
        raise SkipTest("short read of /proc/self/pagemap")
    return (entries & (_PAGEMAP_PRESENT | _PAGEMAP_SWAPPED)) != 0


class _Bytes:
    """Managed memory at ``address``, for ``torch.as_tensor``."""

    def __init__(self, address: int, count: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (count,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
            "strides": None,
        }


def _read_on_device(address: int, device: torch.device) -> None:
    """Read the byte at ``address`` in a kernel of ``device``, as a kernel
    under test reads its operand (a copy to the host need not migrate)."""
    torch.as_tensor(_Bytes(address, 1), device=device).sum().item()


@dataclasses.dataclass(frozen=True)
class PageTouches:
    """Pages of a ``BlockEndTensor`` allocation that left the CPU since
    ``reset``: how far migration was observed."""

    tensor_pages: int
    # Pages gone behind the tensor's end, and the offset from the tensor's end
    # of the end of the farthest of them (0: none).
    past_end_pages: int
    past_end_reach: int
    # Pages gone in front of the tensor's first block, and the offset from
    # the tensor's begin back to the begin of the lowest of them (0: none).
    front_pages: int
    front_reach: int
    # The page that a device read of one byte in that side's margin asked for,
    # once these counts were taken, is off the CPU after the read.
    front_seen: bool
    behind_seen: bool

    @property
    def observable(self) -> bool:
        """Counts of zero say that nothing was touched where the probe
        watches (behind the tensor's end, in front of its first block): the
        kernel's reads of the tensor itself were seen, and so was the device
        read in each margin. A count above zero needs none of this, so a
        caller judges the counts first (``require_inside``)."""
        return self.tensor_pages > 0 and self.front_seen and self.behind_seen

    def require_inside(self, what: str) -> None:
        """Fail on a page that left the CPU where the probe watches around
        ``what`` (the caller's name for the tensor), behind its end or in
        front of its first block, whatever the device reads in the margins
        showed; then skip (``unittest.SkipTest``) an observation whose
        counts of zero say nothing."""
        if self.past_end_pages:
            raise AssertionError(
                f"pages left the CPU up to {self.past_end_reach} bytes past {what}"
            )
        if self.front_pages:
            raise AssertionError(
                f"pages left the CPU up to {self.front_reach} bytes in front of {what}"
            )
        if not self.observable:
            raise SkipTest("the kernel's page touches are not observable here")


class BlockEndTensor:
    """A CUDA tensor in managed memory that ends where a UVM block ends, with
    ``margin_blocks`` whole blocks of the allocation on each side."""

    def __init__(
        self, shape: Sequence[int], dtype: torch.dtype, *, margin_blocks: int = 1
    ) -> None:
        assert margin_blocks >= 1
        try:
            driver = importlib.import_module("cuda.bindings.driver")
        except ImportError as error:
            raise SkipTest("needs cuda.bindings") from error
        self._driver = driver
        self.shape = tuple(int(extent) for extent in shape)
        # NumPy has no bfloat16: the allocation is exposed as same-width
        # integers and viewed as ``dtype`` on the torch side.
        self._bits = _BITS[torch.empty(0, dtype=dtype).element_size()]
        self.nbytes = int(np.prod(self.shape)) * self._bits.itemsize
        assert self.nbytes > 0
        # The driver calls below need PyTorch's context current on this thread.
        torch.zeros(1, device="cuda")
        # A managed page moves to the device that touches it only where the
        # device shares managed memory with the CPU. Elsewhere the driver
        # keeps the storage on one device or in host memory, and an access
        # does not show in the CPU's page table.
        error, device = driver.cuCtxGetDevice()
        if error != driver.CUresult.CUDA_SUCCESS:
            raise SkipTest(f"no device of the current CUDA context: {error}")
        error, concurrent = driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
            device,
        )
        if error != driver.CUresult.CUDA_SUCCESS:
            raise SkipTest(f"cannot ask the device about managed memory: {error}")
        if not concurrent:
            raise SkipTest("managed memory does not migrate on access on this device")
        blocks = -(-self.nbytes // UVM_BLOCK_BYTES)
        margin = margin_blocks * UVM_BLOCK_BYTES
        # One block of slack to align in, the margin in front, the tensor's
        # blocks and the margin behind them.
        self._size = (1 + blocks) * UVM_BLOCK_BYTES + 2 * margin
        error, pointer = driver.cuMemAllocManaged(
            self._size, driver.CUmemAttach_flags.CU_MEM_ATTACH_GLOBAL.value
        )
        if error != driver.CUresult.CUDA_SUCCESS:
            raise SkipTest(f"no CUDA managed memory: {error}")
        self._region = int(pointer)
        try:
            if self._region % PAGE_BYTES:
                # Pages are read and counted from the allocation's start.
                raise SkipTest("managed memory does not start on a host page")
            aligned = -(-self._region // UVM_BLOCK_BYTES) * UVM_BLOCK_BYTES
            # The tensor's first block: what lies in front of it is the
            # margin, and the slack in front of that.
            self._first_block = aligned + margin
            self.end = self._first_block + blocks * UVM_BLOCK_BYTES
            self.base = self.end - self.nbytes
            assert self._first_block <= self.base
            # The margins' far pages, which ``touches`` reads on the device.
            self._far_pages = (aligned, self.end + margin - PAGE_BYTES)
            assert self._region <= self._far_pages[0]
            assert self._far_pages[1] + PAGE_BYTES <= self._region + self._size
            self._bytes = np.ctypeslib.as_array(
                (ctypes.c_uint8 * self._size).from_address(self._region)
            )
            self._host = np.ctypeslib.as_array(
                (ctypes.c_uint8 * self.nbytes).from_address(self.base)
            )
            self._host = self._host.view(self._bits).reshape(self.shape)
            self.__cuda_array_interface__ = {
                "shape": self.shape,
                "typestr": self._bits.str,
                "data": (self.base, False),
                "version": 3,
                "strides": None,
            }
            self._bytes[:] = 0
            self.tensor = torch.as_tensor(self, device="cuda").view(dtype)
            assert self.tensor.data_ptr() == self.base
            self.reset()
        except BaseException:
            self._free()
            raise

    def write(self, values: torch.Tensor) -> None:
        """Copy a CPU tensor in from the CPU side, then ``reset``.

        A device-side copy would itself migrate the pages it writes.
        """
        assert values.device.type == "cpu" and values.dtype == self.tensor.dtype
        assert tuple(values.shape) == self.shape
        bits = torch.from_numpy(np.empty(0, dtype=self._bits)).dtype
        self._host[...] = values.contiguous().view(bits).numpy()
        self.reset()

    def _resident(self) -> np.ndarray:
        return cpu_resident_pages(self._region, self._size)

    def reset(self) -> None:
        """Bring every page back to the CPU: the start of an observation."""
        torch.cuda.synchronize(self.tensor.device)
        # One CPU write per page migrates it back without changing its bytes.
        self._bytes[::PAGE_BYTES] += 0
        if not self._resident().all():
            raise SkipTest("managed pages do not show as CPU resident")

    def read_on_device(self, address: int) -> None:
        """Read the byte at ``address`` of the allocation in a kernel of the
        tensor's device: what a stray access of a kernel under test does to a
        page, for a control. The allocation is mapped from its first byte to
        its last, so the read moves a page and faults nothing."""
        assert self._region <= address < self._region + self._size
        _read_on_device(address, self.tensor.device)

    def touches(self) -> PageTouches:
        """What left the CPU since ``reset`` (synchronizes the device).

        The counts are taken first. Then the far page of each margin is read
        on the device, and ``front_seen`` and ``behind_seen`` say whether the
        page of that side is off the CPU after its read: a margin that does
        not show a read shows no stray access either, so its count of zero
        says nothing, while a page that was counted left the CPU whatever
        these reads show. The far pages are the ones a stray access is least
        likely to have taken: each read asks for the page of its margin that
        lies farthest from the tensor, and for none of the pages nearest it.
        ``reset`` starts the next observation: a second call without it
        counts the pages of these two reads.
        """
        device = self.tensor.device
        torch.cuda.synchronize(device)
        gone = np.flatnonzero(~self._resident()) * PAGE_BYTES + self._region
        first = self.base // PAGE_BYTES * PAGE_BYTES
        past = gone[gone >= self.end]
        front = gone[gone < self._first_block]
        for page in self._far_pages:
            _read_on_device(page, device)
        torch.cuda.synchronize(device)
        resident = self._resident()
        front_seen, behind_seen = (
            not resident[(page - self._region) // PAGE_BYTES]
            for page in self._far_pages
        )
        return PageTouches(
            tensor_pages=int(((gone >= first) & (gone < self.end)).sum()),
            past_end_pages=len(past),
            past_end_reach=int(past.max()) + PAGE_BYTES - self.end if len(past) else 0,
            front_pages=len(front),
            front_reach=self.base - int(front.min()) if len(front) else 0,
            front_seen=front_seen,
            behind_seen=behind_seen,
        )

    def _free(self) -> None:
        (error,) = self._driver.cuMemFree(self._region)
        assert error == self._driver.CUresult.CUDA_SUCCESS, error

    def close(self) -> None:
        torch.cuda.synchronize(self.tensor.device)
        del self.tensor, self._host, self._bytes
        self._free()


@contextmanager
def tensor_at_block_end(
    shape: Sequence[int], dtype: torch.dtype = torch.float32, *, margin_blocks: int = 1
) -> Iterator[BlockEndTensor]:
    """A zero-filled CUDA tensor of ``shape`` between observable pages:
    ``margin_blocks`` whole UVM blocks behind its end and as many in front of
    its first block.

    ``.write(values)`` fills it from the CPU, ``.reset()`` starts an
    observation and ``.touches()`` ends it, around the launches in between;
    ``PageTouches.require_inside`` judges what it returns.
    An operand that ends where the tensor ends is a slice or a view of
    ``.tensor``.
    Raises ``unittest.SkipTest`` when page touches cannot be observed here.
    """
    probe = BlockEndTensor(shape, dtype, margin_blocks=margin_blocks)
    try:
        yield probe
    finally:
        probe.close()
