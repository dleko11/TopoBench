"""Chordless-cycle (ring) lifting: enumeration, ownership and locality.

A ring is a cycle of length 3..K without chords, i.e. a cycle that is an
induced subgraph; these are the 2-cells of the CWN ring lifting. Rings are
determined by local structure: every vertex of a ring lies within
``K // 2`` hops of any other, and whether it has a chord depends only on
edges among its vertices. A worker that holds the subgraph induced on its
core and ``K // 2``-hop halo therefore finds exactly the global rings whose
owner (lowest-ranked vertex) is in its core, for any partition.

Enumeration runs in a small C++ kernel (``rings_kernel.cpp``) compiled on
first use and loaded with ctypes.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "rings_kernel.cpp"
_LOCK = threading.Lock()
_LIB = None


def _library() -> ctypes.CDLL:
    """Compile (if needed) and load the ring kernel.

    Returns
    -------
    ctypes.CDLL
        The loaded shared library.
    """
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        cache = Path(
            os.environ.get("TOPOBENCH_KERNEL_CACHE", _HERE / "_build")
        )
        cache.mkdir(parents=True, exist_ok=True)
        suffix = ".dylib" if os.uname().sysname == "Darwin" else ".so"
        target = cache / f"rings_kernel{suffix}"
        if (
            not target.exists()
            or target.stat().st_mtime < _SOURCE.stat().st_mtime
        ):
            with tempfile.NamedTemporaryFile(
                dir=cache, suffix=suffix, delete=False
            ) as handle:
                tmp = handle.name
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    str(_SOURCE),
                    "-o",
                    tmp,
                ],
                check=True,
            )
            os.replace(tmp, target)  # atomic, safe with concurrent builds
        lib = ctypes.CDLL(str(target))
        ptr = ctypes.POINTER(ctypes.c_int64)
        lib.rings_count.restype = ctypes.c_int64
        lib.rings_count.argtypes = [
            ctypes.c_int64, ptr, ptr, ptr, ctypes.c_int,
            ptr, ctypes.c_int64, ptr, ctypes.c_int,
        ]  # fmt: skip
        lib.rings_list.restype = None
        lib.rings_list.argtypes = [
            ctypes.c_int64, ptr, ptr, ptr, ctypes.c_int,
            ptr, ctypes.c_int64, ptr, ptr, ctypes.c_int,
        ]  # fmt: skip
        _LIB = lib
        return lib


def _ptr(tensor: torch.Tensor):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_int64))


def degree_rank(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Rank vertices by decreasing degree, ties by id (rank 0 = largest).

    Parameters
    ----------
    edges : torch.Tensor
        Canonical ``(2, m)`` edges.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    torch.Tensor
        Rank of every vertex.
    """
    degree = torch.bincount(edges.flatten(), minlength=num_nodes)
    order = torch.argsort(-degree, stable=True)
    rank = torch.empty(num_nodes, dtype=torch.long)
    rank[order] = torch.arange(num_nodes)
    return rank


def _csr(edges: torch.Tensor, num_nodes: int):
    src = torch.cat([edges[0], edges[1]])
    dst = torch.cat([edges[1], edges[0]])
    order = torch.argsort(src * num_nodes + dst)
    adj = dst[order].contiguous()
    offset = torch.zeros(num_nodes + 1, dtype=torch.long)
    offset[1:] = torch.bincount(src, minlength=num_nodes).cumsum(0)
    return offset, adj


def chordless_rings(
    edges: torch.Tensor,
    num_nodes: int,
    max_length: int,
    rank: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
    threads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enumerate the rings of length 3..``max_length`` owned by ``starts``.

    Each ring is returned once, as the row ``[s, p1, ..., p_{L-1}, -1, ...]``
    walking the cycle from its owner ``s`` (lowest rank) towards the
    lower-ranked of its two neighbours.

    Parameters
    ----------
    edges : torch.Tensor
        Canonical ``(2, m)`` edges (``src < dst``, no duplicates).
    num_nodes : int
        Number of nodes.
    max_length : int
        Longest ring length ``K``.
    rank : torch.Tensor, optional
        Total order of the vertices; defaults to ``degree_rank``.
    starts : torch.Tensor, optional
        Owners to enumerate from; defaults to all vertices. Rings come out
        grouped by owner, in the order of ``starts``.
    threads : int, optional
        Worker threads; defaults to the CPU count.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Rings as an ``(R, K)`` long tensor padded with ``-1``, and the number
        of rings owned by each start.
    """
    if max_length < 3:
        raise ValueError("Rings have at least three vertices.")
    lib = _library()
    edges = edges.long()
    if rank is None:
        rank = degree_rank(edges, num_nodes)
    if starts is None:
        starts = torch.arange(num_nodes)
    rank = rank.long().contiguous()
    starts = starts.long().contiguous()
    threads = threads or os.cpu_count() or 1
    offset, adj = _csr(edges, num_nodes)
    counts = torch.zeros(starts.numel(), dtype=torch.long)
    total = lib.rings_count(
        num_nodes, _ptr(offset), _ptr(adj), _ptr(rank), max_length,
        _ptr(starts), starts.numel(), _ptr(counts), threads,
    )  # fmt: skip
    rings = torch.empty((total, max_length), dtype=torch.long)
    positions = (counts.cumsum(0) - counts).contiguous()
    if total:
        lib.rings_list(
            num_nodes, _ptr(offset), _ptr(adj), _ptr(rank), max_length,
            _ptr(starts), starts.numel(), _ptr(positions), _ptr(rings),
            threads,
        )  # fmt: skip
    return rings, counts


def ring_lengths(rings: torch.Tensor) -> torch.Tensor:
    """Number of vertices of each padded ring.

    Parameters
    ----------
    rings : torch.Tensor
        ``(R, K)`` rings padded with ``-1``.

    Returns
    -------
    torch.Tensor
        Length of every ring.
    """
    return (rings >= 0).sum(1)


def ring_edges(rings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Boundary edges of each ring, as canonical ``(u, v)`` pairs.

    Parameters
    ----------
    rings : torch.Tensor
        ``(R, K)`` rings padded with ``-1``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Edges as ``(E, 2)`` with ``u < v``, and the ring of each edge.
    """
    lengths = ring_lengths(rings)
    width = rings.size(1)
    column = torch.arange(width)
    nxt = (column.view(1, -1) + 1) % lengths.view(-1, 1)  # wraps per ring
    valid = column.view(1, -1) < lengths.view(-1, 1)
    u = rings[valid]
    v = rings.gather(1, nxt.clamp(max=width - 1))[valid]
    owner = torch.arange(rings.size(0)).view(-1, 1).expand_as(rings)[valid]
    return torch.stack([torch.minimum(u, v), torch.maximum(u, v)], 1), owner


def ring_keys(rings: torch.Tensor) -> list[tuple[int, ...]]:
    """Vertex sets of rings as sorted tuples (a ring is fixed by its vertices).

    Parameters
    ----------
    rings : torch.Tensor
        ``(R, K)`` rings padded with ``-1``.

    Returns
    -------
    list[tuple[int, ...]]
        One sorted vertex tuple per ring.
    """
    return [tuple(sorted(v for v in row if v >= 0)) for row in rings.tolist()]


def ball(edges: torch.Tensor, seeds: torch.Tensor, num_nodes: int, hops: int):
    """Nodes within ``hops`` of ``seeds`` (boolean mask).

    Parameters
    ----------
    edges : torch.Tensor
        Canonical ``(2, m)`` edges.
    seeds : torch.Tensor
        Boolean mask or index tensor of seed nodes.
    num_nodes : int
        Number of nodes.
    hops : int
        Radius.

    Returns
    -------
    torch.Tensor
        Boolean mask of the ball.
    """
    inside = torch.zeros(num_nodes, dtype=torch.bool)
    inside[seeds] = True
    src, dst = edges
    for _ in range(hops):
        grown = inside.clone()
        grown[dst[inside[src]]] = True
        grown[src[inside[dst]]] = True
        if torch.equal(grown, inside):
            break
        inside = grown
    return inside


def worker_rings(
    edges: torch.Tensor,
    num_nodes: int,
    part: torch.Tensor,
    worker: int,
    max_length: int,
    rank: torch.Tensor,
    threads: int | None = None,
    hops: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rings a worker owns, found from its core and ``K // 2``-hop halo only.

    Parameters
    ----------
    edges : torch.Tensor
        Canonical global edges.
    num_nodes : int
        Number of nodes.
    part : torch.Tensor
        Worker id of every node.
    worker : int
        Worker id.
    max_length : int
        Longest ring length ``K``.
    rank : torch.Tensor
        Global vertex order (owner = lowest-ranked vertex).
    threads : int, optional
        Kernel threads.
    hops : int, optional
        Halo radius; ``K // 2`` (the default) is the smallest exact one.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Owned rings in global ids, and the sorted global ids of the local
        (core plus halo) nodes.
    """
    core = part == worker
    local = ball(
        edges, core, num_nodes, max_length // 2 if hops is None else hops
    )
    nodes = local.nonzero().flatten()
    to_local = torch.full((num_nodes,), -1, dtype=torch.long)
    to_local[nodes] = torch.arange(nodes.numel())
    induced = edges[:, local[edges[0]] & local[edges[1]]]
    local_core = to_local[core.nonzero().flatten()]
    local_rank = rank[nodes]
    starts = local_core[torch.argsort(local_rank[local_core])]
    rings, _ = chordless_rings(
        to_local[induced],
        nodes.numel(),
        max_length,
        rank=local_rank,
        starts=starts,
        threads=threads,
    )
    padded = rings.clone()
    padded[rings >= 0] = nodes[rings[rings >= 0]]
    return padded, nodes
