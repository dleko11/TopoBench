"""Keep an idle runner's standing GPU tensors in pinned host memory.

A runner's standing structure (cells, boundary matrices, exchange plans,
encoder statistics) stays on the GPU between forward passes. Inductive
training has two runners, the training graph for every step and the full
graph for evaluation, and only one is in use at a time. ``HostParking``
moves every GPU tensor reachable from a runner to pinned host memory and
back, so the idle runner occupies host memory instead.

The structure is constant, so it is copied to the host once: a later
``park`` only drops the GPU copies, and ``unpark`` copies the host values
back bit for bit. Model parameters (anything inside a ``torch.nn.Module``)
are never moved, and tensors already on the host stay where they are.
Aliasing is preserved: a tensor reachable twice is moved once.
"""

from __future__ import annotations

import weakref

import torch

from topobench.distributed.pinned import pinned_empty

# Objects whose attributes are searched for tensors: this repository's
# classes (runners, plans, operators, encoders) and plain containers.
_OWNED_MODULES = ("topobench", "__main__", "scripts")


def _walk_into(value) -> bool:
    if isinstance(value, torch.nn.Module) or isinstance(value, type):
        return False
    module = type(value).__module__ or ""
    return hasattr(value, "__dict__") and module.startswith(_OWNED_MODULES)


def _map_tensors(value, fn, memo: dict, root: bool = False):
    """Replace every tensor reachable from ``value`` with ``fn(tensor)``.

    Lists, dicts and objects are updated in place; tuples are rebuilt. The
    root object's attributes are always searched; deeper objects only when
    they belong to this repository.

    Returns
    -------
    object
        ``value`` or, for a tuple, its rebuilt copy.
    """
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, torch.Tensor):
        memo[key] = fn(value)
        return memo[key]
    if isinstance(value, list):
        memo[key] = value
        for index, item in enumerate(value):
            value[index] = _map_tensors(item, fn, memo)
        return value
    if isinstance(value, dict):
        memo[key] = value
        for item_key in list(value):
            value[item_key] = _map_tensors(value[item_key], fn, memo)
        return value
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        memo[key] = rebuilt = tuple(_map_tensors(v, fn, memo) for v in value)
        return rebuilt
    if _walk_into(value) or (
        root
        and hasattr(value, "__dict__")
        and not isinstance(value, torch.nn.Module)
    ):
        memo[key] = value
        attributes = vars(value)
        for name in list(attributes):
            attributes[name] = _map_tensors(attributes[name], fn, memo)
        return value
    return value


class HostParking:
    """Move a runner's GPU tensors to pinned host memory and back.

    Parameters
    ----------
    root : object
        Runner whose reachable tensors are moved.

    Attributes
    ----------
    parked : bool
        Whether the runner's tensors are on the host.
    parked_bytes : int
        Bytes moved off the GPU by the last ``park``.
    """

    def __init__(self, root) -> None:
        self.root = root
        self.parked = False
        self.parked_bytes = 0
        self._home = {}  # id(host copy) -> (host copy, device)
        self._restored = {}  # id(GPU copy) -> (weakref to it, host copy)

    def park(self) -> int:
        """Move the runner's GPU tensors to pinned host memory.

        Returns
        -------
        int
            Bytes freed on the GPU.
        """
        if self.parked:
            return 0
        moved = 0
        devices = set()

        def to_host(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal moved
            if tensor.device.type != "cuda" or tensor.requires_grad:
                return tensor
            devices.add(tensor.device)
            moved += tensor.numel() * tensor.element_size()
            entry = self._restored.get(id(tensor))
            if entry is not None and entry[0]() is tensor:
                return entry[1]  # unchanged since the last unpark
            host = pinned_empty(tensor.shape, tensor.dtype, tensor.device)
            host.copy_(tensor, non_blocking=True)
            self._home[id(host)] = (host, tensor.device)
            return host

        _map_tensors(self.root, to_host, {}, root=True)
        for device in devices:
            torch.cuda.synchronize(device)
        self._restored.clear()
        self.parked, self.parked_bytes = True, moved
        return moved

    def unpark(self) -> None:
        """Copy the parked tensors back to their GPUs."""
        if not self.parked:
            return

        def to_device(tensor: torch.Tensor) -> torch.Tensor:
            entry = self._home.get(id(tensor))
            if entry is None or entry[0] is not tensor:
                return tensor
            restored = tensor.to(entry[1], non_blocking=True)
            self._restored[id(restored)] = (weakref.ref(restored), tensor)
            return restored

        _map_tensors(self.root, to_device, {}, root=True)
        self.parked = False


class Residency:
    """Keep only the runner in use on the GPU.

    Runners are added as they are built; each is parked right away, so the
    next one is built without it on the GPU.
    """

    def __init__(self) -> None:
        self.parking = {}
        self.current = None

    def add(self, name: str, runner) -> int:
        """Register a runner and park it.

        Parameters
        ----------
        name : str
            Runner name.
        runner : object
            Runner whose GPU tensors are moved.

        Returns
        -------
        int
            Bytes freed on the GPU.
        """
        self.parking[name] = HostParking(runner)
        return self.parking[name].park()

    def use(self, name: str) -> None:
        """Park every other runner, then bring ``name`` back to the GPU.

        Parameters
        ----------
        name : str
            Runner to make resident.
        """
        if name == self.current:
            return
        for other, parking in self.parking.items():
            if other != name:
                parking.park()
        self.parking[name].unpark()
        self.current = name


__all__ = ["HostParking", "Residency"]
