"""Back every GPU tensor with CUDA managed (unified) memory.

``enable()`` swaps PyTorch's CUDA allocator for ``managed_alloc.cpp``, which
allocates with ``cudaMallocManaged``. A process can then hold more than its
GPU's memory: the driver migrates pages to the GPU when a kernel touches
them and evicts cold pages to host memory. Nothing in the model or the
distributed runtime changes, so the same exact computation runs with fewer
GPUs than its memory would otherwise need; the price is page migration
whenever the working set exceeds the GPU.

``enable()`` must run before the process allocates any CUDA memory. The
allocator replaces PyTorch's caching allocator, so its memory statistics
come from ``peak_bytes`` and friends here, not from ``torch.cuda``.
Set ``TB_MANAGED_ADVISE`` to ``preferred`` or ``accessed`` to pass that
``cudaMemAdvise`` hint for every allocation (default: none).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("managed_alloc.cpp")
_library = None


def _build() -> str:
    """Compile the allocator into a private directory.

    Returns
    -------
    str
        Path of the shared library.
    """
    directory = tempfile.mkdtemp(prefix="tb_managed_")
    target = os.path.join(directory, "managed_alloc.so")
    compiler = os.environ.get("CXX", "g++")
    subprocess.run(
        [compiler, "-O2", "-shared", "-fPIC", "-std=c++17", str(_SOURCE),
         "-o", target, "-ldl"],
        check=True,
    )  # fmt: skip
    return target


def enable() -> None:
    """Route every later CUDA allocation of this process to managed memory.

    Raises
    ------
    RuntimeError
        If CUDA memory was already allocated by PyTorch's allocator.
    """
    global _library
    if _library is not None:
        return
    path = _build()
    allocator = torch.cuda.memory.CUDAPluggableAllocator(
        path, "tb_managed_malloc", "tb_managed_free"
    )
    torch.cuda.memory.change_current_allocator(allocator)
    _library = ctypes.CDLL(path)
    for name in ("tb_managed_allocated", "tb_managed_peak",
                 "tb_managed_reserved"):  # fmt: skip
        getattr(_library, name).restype = ctypes.c_size_t


def enabled() -> bool:
    """Whether this process allocates managed memory.

    Returns
    -------
    bool
        True after ``enable``.
    """
    return _library is not None


def allocated_bytes() -> int:
    """Bytes of live tensors.

    Returns
    -------
    int
        Allocated bytes (sizes rounded as the allocator rounds them).
    """
    return int(_library.tb_managed_allocated())


def peak_bytes() -> int:
    """Peak of ``allocated_bytes`` since the last ``reset_peak``.

    Returns
    -------
    int
        Peak allocated bytes.
    """
    return int(_library.tb_managed_peak())


def reserved_bytes() -> int:
    """Managed bytes obtained from the driver (live plus cached blocks).

    Returns
    -------
    int
        Reserved bytes.
    """
    return int(_library.tb_managed_reserved())


def reset_peak() -> None:
    """Restart the peak at the current allocation."""
    _library.tb_managed_reset_peak()


__all__ = [
    "allocated_bytes",
    "enable",
    "enabled",
    "peak_bytes",
    "reserved_bytes",
    "reset_peak",
]
