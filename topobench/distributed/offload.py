"""Keep the activations saved for backward in host memory.

During a training forward pass, autograd keeps tensors for the backward pass
(layer inputs, nonlinearity outputs, ...). ``OffloadActivations`` moves each
large saved floating-point tensor to pinned host memory when it is saved and
copies it back when the backward pass needs it, so GPU memory holds the
standing structure plus the working set of the current operation. The
values are bit-identical; the cost is the host transfers.

Transfers are kept cheap:

* host buffers are page-locked once and reused by later steps (the same
  graph saves the same shapes every step), with exactly the bytes needed,
  on the GPU's NUMA node;
* copies to the host run on a side stream, overlapping the forward pass;
  the GPU tensor is released when its copy has finished;
* a tensor saved by several operations is copied once.

Sparse matrices, integer tensors and small tensors stay on the GPU: they
are standing structure or cheap, and copying them every step would only
add traffic.
"""

from __future__ import annotations

import weakref
from collections import defaultdict

import torch

from topobench.distributed.pinned import pinned_empty


class OffloadActivations(torch.autograd.graph.saved_tensors_hooks):
    """Saved-tensor hooks that park large activations in pinned host memory.

    Call ``reset`` after each training step (after its backward pass), which
    returns the buffers of that step to the pool.

    Parameters
    ----------
    min_bytes : int, optional
        Tensors smaller than this stay on the GPU.

    Attributes
    ----------
    offloaded_bytes : int
        Bytes moved to the host since the last ``reset``.
    pinned_bytes : int
        Page-locked host bytes held by the pool.
    """

    def __init__(self, min_bytes: int = 1 << 20) -> None:
        self.min_bytes = min_bytes
        self.offloaded_bytes = 0
        self.pinned_bytes = 0
        self._pool = defaultdict(list)  # (numel, dtype) -> free buffers
        self._in_use = []
        self._packed = {}  # id(tensor) -> (weakref, version, packed)
        self._streams = {}

        def pack(tensor: torch.Tensor):
            if (
                tensor.device.type != "cuda"
                or tensor.is_sparse
                or tensor.layout != torch.strided
                or not tensor.is_floating_point()
                or tensor.numel() * tensor.element_size() < self.min_bytes
            ):
                return tensor
            seen = self._packed.get(id(tensor))
            if (
                seen is not None
                and seen[0]() is tensor
                and seen[1] == tensor._version
            ):
                return seen[2]
            packed = self._to_host(tensor)
            self._packed[id(tensor)] = (
                weakref.ref(tensor),
                tensor._version,
                packed,
            )
            return packed

        def unpack(packed):
            if not isinstance(packed, tuple):
                return packed
            host, event, device, shape = packed
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)
            restored = torch.empty(shape, dtype=host.dtype, device=device)
            restored.copy_(host.view(shape), non_blocking=True)
            return restored

        super().__init__(pack, unpack)

    def _buffer(self, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
        free = self._pool[(numel, dtype)]
        if free:
            buffer = free.pop()
        else:
            buffer = pinned_empty((numel,), dtype, device)
            self.pinned_bytes += buffer.numel() * buffer.element_size()
        self._in_use.append(((numel, dtype), buffer))
        return buffer

    def _to_host(self, tensor: torch.Tensor):
        device = tensor.device
        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = torch.cuda.Stream(device)
        buffer = self._buffer(tensor.numel(), tensor.dtype, device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            buffer.view(tensor.shape).copy_(tensor, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        tensor.record_stream(stream)  # keep its memory until the copy ends
        self.offloaded_bytes += tensor.numel() * tensor.element_size()
        return (buffer, event, device, tensor.shape)

    def reset(self) -> int:
        """Return this step's buffers to the pool and the bytes moved.

        Returns
        -------
        int
            Bytes moved to the host since the last reset.
        """
        for stream in self._streams.values():
            stream.synchronize()
        for device in self._streams:
            torch.cuda.synchronize(device)
        for key, buffer in self._in_use:
            self._pool[key].append(buffer)
        self._in_use.clear()
        self._packed.clear()
        moved, self.offloaded_bytes = self.offloaded_bytes, 0
        return moved


__all__ = ["OffloadActivations"]
