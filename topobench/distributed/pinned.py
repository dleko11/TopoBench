"""Page-locked host tensors of exactly the requested size.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching host
allocator, which rounds every allocation up to a power of two: a 9 GB buffer
pins 16 GB. With several processes per node parking gigabytes each, that
waste matters. ``pinned_empty`` allocates ordinary host memory and
page-locks exactly its bytes with ``cudaHostRegister``; the registration is
dropped when the tensor is garbage collected.
"""

from __future__ import annotations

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


__all__ = ["pinned_empty"]
