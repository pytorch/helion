"""Whether the current stream of a CUDA device is capturing a graph.

The host helpers that keep a workspace or a table per stream ask this
before a launch: under a capture the launch gets tensors of its own, which
the graph then owns.  The module needs Torch alone, so the helpers that a
standalone export copies can import it.

What the helpers keep is keyed by the stream's queue (the launcher's
``stream_queue``): the raw handle, and for CUDA's per-thread default stream
(``cudaStreamPerThread``, handle 2, which a program selects with
``torch.cuda.ExternalStream(2)``), which is a queue of its own in every host
thread under one handle, the handle with the thread.  Torch's allocator
keeps its free blocks per handle and does not tell those queues apart: a
block that one thread drops while its queue still has work for it can be
handed to another thread, whatever the helpers keep.
"""

from __future__ import annotations

import torch


def stream_capturing(index: int, stream: int | None = None) -> bool:
    """Whether the current stream of the CUDA device ``index`` is capturing
    a graph; ``stream`` is that stream's raw handle, from a caller that has
    read it for a key of its own.

    ``torch.cuda.is_current_stream_capturing`` answers for the thread's
    current device, which need not be the device of a launch's tensors:
    another device is made current for the question, and only that case
    pays for the switch.  The default stream, whose raw handle is zero, is
    not asked: CUDA captures no launch of it, and nearly every launch is on
    it.
    """
    if stream is None:
        stream = torch._C._cuda_getCurrentRawStream(index)
    if not stream:
        return False
    if index == torch.cuda.current_device():
        # (``torch.cuda.is_current_stream_capturing`` without its Python frame.)
        return torch._C._cuda_isCurrentStreamCapturing()
    with torch.cuda.device(index):
        return torch._C._cuda_isCurrentStreamCapturing()
