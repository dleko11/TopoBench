"""Page-locked host tensors of exactly the requested size.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching host
allocator, which rounds every allocation up to a power of two: a 9 GB buffer
pins 16 GB. With several processes per node parking gigabytes each, that
waste matters. ``pinned_empty`` allocates ordinary host memory and
page-locks exactly its bytes with ``cudaHostRegister``; the registration is
dropped when the tensor is garbage collected.

Given a GPU, the buffer's pages are also placed on that GPU's NUMA node
(``mbind``) before they are locked. Copies to host memory on another node
cross the socket interconnect; on an 8-GPU A100 node with every GPU copying
at once, that cut device-to-host bandwidth from about 9 to 0.7 GB/s for
GPUs sharing a PCIe switch (``scripts/distributed/host_bandwidth.py``).
"""

from __future__ import annotations

import ctypes
import os
import platform
import weakref

import torch


def _unregister(pointer: int) -> None:
    try:
        torch.cuda.cudart().cudaHostUnregister(pointer)
    except Exception:  # interpreter shutdown
        pass


def _gpu_sysfs(device: torch.device) -> str | None:
    """Sysfs directory of the GPU's PCI device, or ``None``."""
    try:
        runtime = ctypes.CDLL("libcudart.so.12")
        bus = ctypes.create_string_buffer(32)
        index = torch.device(device).index or 0
        if runtime.cudaDeviceGetPCIBusId(bus, 32, index) != 0:
            return None
    except (OSError, AttributeError):
        return None
    path = f"/sys/bus/pci/devices/{bus.value.decode().lower()}"
    return path if os.path.isdir(path) else None


def gpu_numa_node(device: torch.device) -> int:
    """NUMA node of the GPU's PCI device (-1 if unknown).

    Parameters
    ----------
    device : torch.device
        CUDA device.

    Returns
    -------
    int
        Node id.
    """
    path = _gpu_sysfs(device)
    try:
        return int(open(f"{path}/numa_node").read()) if path else -1
    except (OSError, ValueError):
        return -1


def _place_on_node(pointer: int, size: int, node: int) -> bool:
    """Ask Linux to allocate the pages of a range on one NUMA node.

    Returns
    -------
    bool
        Whether the policy was set.
    """
    if node < 0 or node >= 64 or platform.machine() != "x86_64":
        return False
    page = os.sysconf("SC_PAGE_SIZE")
    start = (pointer + page - 1) // page * page
    end = (pointer + size) // page * page
    if end <= start:
        return False
    mask = ctypes.c_ulong(1 << node)
    libc = ctypes.CDLL(None, use_errno=True)
    mbind, bind = 237, 2  # SYS_mbind and MPOL_BIND on x86_64
    result = libc.syscall(
        mbind,
        ctypes.c_void_p(start),
        ctypes.c_ulong(end - start),
        bind,
        ctypes.byref(mask),
        ctypes.c_ulong(65),
        0,
    )
    return result == 0


def pinned_empty(
    shape, dtype: torch.dtype, device: torch.device | None = None
) -> torch.Tensor:
    """Uninitialised page-locked host tensor.

    Falls back to PyTorch's pinned allocator if registration fails.

    Parameters
    ----------
    shape : sequence of int
        Tensor shape.
    dtype : torch.dtype
        Tensor dtype.
    device : torch.device, optional
        GPU that will copy to and from the buffer; its pages are placed on
        that GPU's NUMA node.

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
    if device is not None and torch.device(device).type == "cuda":
        _place_on_node(pointer, size, gpu_numa_node(device))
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
    path = _gpu_sysfs(device)
    try:
        cpulist = open(f"{path}/local_cpulist").read().strip() if path else ""
    except OSError:
        return set()
    cpus = set()
    for chunk in filter(None, cpulist.split(",")):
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


__all__ = ["bind_to_gpu", "gpu_local_cpus", "gpu_numa_node", "pinned_empty"]
