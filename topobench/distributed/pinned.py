"""Page-locked host tensors of exactly the requested size.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching host
allocator, which rounds every allocation up to a power of two: a 9 GB buffer
pins 16 GB. With several processes per node parking gigabytes each, that
waste matters. ``pinned_empty`` allocates ordinary host memory and
page-locks exactly its bytes with ``cudaHostRegister``; the registration is
dropped when the tensor is garbage collected.
"""

from __future__ import annotations

import ctypes
import os
import weakref

import torch


def _unregister(pointer: int) -> None:
    try:
        torch.cuda.cudart().cudaHostUnregister(pointer)
    except Exception:  # interpreter shutdown
        pass


def pinned_empty(shape, dtype: torch.dtype) -> torch.Tensor:
    """Uninitialised page-locked host tensor.

    Falls back to PyTorch's pinned allocator if registration fails.

    Parameters
    ----------
    shape : sequence of int
        Tensor shape.
    dtype : torch.dtype
        Tensor dtype.

    Returns
    -------
    torch.Tensor
        Contiguous host tensor whose pages are locked.
    """
    tensor = torch.empty(shape, dtype=dtype)
    size = tensor.numel() * tensor.element_size()
    if size == 0:
        return tensor
    pointer = tensor.data_ptr()
    try:
        error = torch.cuda.cudart().cudaHostRegister(pointer, size, 0)
        failed = int(error) != 0
    except Exception:
        failed = True
    if failed:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    weakref.finalize(tensor, _unregister, pointer)
    return tensor


def gpu_local_cpus(device: torch.device) -> set[int]:
    """CPUs attached to the GPU's NUMA node (empty if unknown).

    Parameters
    ----------
    device : torch.device
        CUDA device.

    Returns
    -------
    set[int]
        CPU ids from ``/sys/bus/pci/devices/<bus id>/local_cpulist``.
    """
    try:
        runtime = ctypes.CDLL("libcudart.so.12")
        bus = ctypes.create_string_buffer(32)
        index = torch.device(device).index or 0
        if runtime.cudaDeviceGetPCIBusId(bus, 32, index) != 0:
            return set()
        path = f"/sys/bus/pci/devices/{bus.value.decode().lower()}"
        cpulist = open(f"{path}/local_cpulist").read().strip()
    except (OSError, AttributeError):
        return set()
    cpus = set()
    for chunk in cpulist.split(","):
        first, _, last = chunk.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def bind_to_gpu(device: torch.device) -> list[int]:
    """Run this process on the CPUs of its GPU's NUMA node.

    Host memory is placed on the node of the thread that first touches it,
    so pinned buffers allocated afterwards sit next to the GPU, and copies
    do not cross the socket interconnect.

    Parameters
    ----------
    device : torch.device
        CUDA device.

    Returns
    -------
    list[int]
        The CPUs now in use (unchanged affinity if none are known).
    """
    allowed = os.sched_getaffinity(0)
    local = gpu_local_cpus(device) & allowed
    if local:
        os.sched_setaffinity(0, local)
    return sorted(os.sched_getaffinity(0))


__all__ = ["bind_to_gpu", "gpu_local_cpus", "pinned_empty"]
