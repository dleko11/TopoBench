"""Keep the activations saved for backward in host memory.

During a training forward pass, autograd keeps tensors for the backward pass
(layer inputs, nonlinearity outputs, ...). On large lifted domains these
dominate GPU memory, for every model: the standing structure (cells,
incidence matrices, exchange plans) is a small share. ``OffloadActivations``
moves each large saved floating-point tensor to pinned host memory when it
is saved and copies it back when the backward pass needs it, so GPU memory
holds the standing structure plus the working set of the current operation.
The values are bit-identical; the cost is the host transfers.

Sparse matrices, integer tensors and small tensors stay on the GPU: they
are standing structure or cheap, and copying them every step would only
add traffic.
"""

from __future__ import annotations

import torch


class OffloadActivations(torch.autograd.graph.saved_tensors_hooks):
    """Saved-tensor hooks that park large activations in pinned host memory.

    Parameters
    ----------
    min_bytes : int, optional
        Tensors smaller than this stay on the GPU.

    Attributes
    ----------
    offloaded_bytes : int
        Bytes moved to the host since the last ``reset``.
    """

    def __init__(self, min_bytes: int = 1 << 20) -> None:
        self.min_bytes = min_bytes
        self.offloaded_bytes = 0

        def pack(tensor: torch.Tensor):
            if (
                tensor.device.type != "cuda"
                or tensor.is_sparse
                or not tensor.is_floating_point()
                or tensor.numel() * tensor.element_size() < self.min_bytes
            ):
                return tensor
            host = torch.empty(
                tensor.size(), dtype=tensor.dtype, pin_memory=True
            )
            host.copy_(tensor, non_blocking=True)
            self.offloaded_bytes += host.numel() * host.element_size()
            return (tensor.device, host)

        def unpack(packed):
            if isinstance(packed, tuple):
                device, host = packed
                return host.to(device, non_blocking=True)
            return packed

        super().__init__(pack, unpack)

    def reset(self) -> int:
        """Return and clear the offloaded byte count.

        Returns
        -------
        int
            Bytes moved to the host since the last reset.
        """
        moved, self.offloaded_bytes = self.offloaded_bytes, 0
        return moved
