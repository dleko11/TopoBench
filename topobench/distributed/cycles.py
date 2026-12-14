"""Cycle-basis cell complexes: lift the whole graph once, then partition the cells.

TopoBench's cycle liftings take their 2-cells from ``networkx.cycle_basis``.
That basis is fundamental to one spanning forest of the whole graph, and the
forest depends on every edge and on the edge order. A worker therefore
cannot lift its own piece, as it does with cliques or rings. Instead, rank 0
lifts the whole graph once with the recipe of ``CellCycleLiftingSelective``
(``cycle_basis_cells``). Every worker then keeps the cycles it owns and
builds its operators from the global list (``build_cycle_shard``).

``CellCycleLiftingSelective`` (the lifting of Cluster-TNN's CWN runs)
differs from the ring and fast cycle liftings in two ways, and the shard
reproduces both:

* Its incidences keep their orientation signs. ``B_1`` is -1 at an edge's
  lower endpoint and +1 at the higher one. ``B_2`` is +1 where the cycle's
  walk goes up an edge (from its lower to its higher endpoint) and -1 where
  it goes down.
* With ``adjacency_strategy="pairs"``, the edge up-adjacency is binary
  (1 if two edges share at least one cycle). It is not the counted
  off-diagonal of ``|B_2||B_2|^T``.
"""

from __future__ import annotations

import time

import networkx as nx
import torch

from topobench.distributed.halo import WorkerShard, drop_one_faces


def cycle_basis_cells(
    edge_index: torch.Tensor, num_nodes: int, max_length: int | None
) -> torch.Tensor:
    """List the 2-cells ``CellCycleLiftingSelective`` lifts, in its order.

    The graph is built as ``_generate_graph_from_data`` builds it (nodes
    ``0..n-1``, then the edges in ``edge_index`` order), because the basis
    depends on that order.

    Parameters
    ----------
    edge_index : torch.Tensor
        Edge index, exactly as handed to the lifting.
    num_nodes : int
        Number of nodes.
    max_length : int or None
        Longest cycle kept (``max_cell_length``); ``None`` keeps all.

    Returns
    -------
    torch.Tensor
        ``(C, K)`` cycles as walks, padded with ``-1``. Row order and walk
        direction are those of the lifting, so the incidence signs match.
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_index.t().tolist())
    cycles = [
        cycle
        for cycle in nx.cycle_basis(graph)
        if len(cycle) != 1 and (max_length is None or len(cycle) <= max_length)
    ]
    width = max_length or max((len(cycle) for cycle in cycles), default=3)
    out = torch.full((len(cycles), width), -1, dtype=torch.long)
    for row, cycle in enumerate(cycles):
        out[row, : len(cycle)] = torch.tensor(cycle, dtype=torch.long)
    return out


def cycle_edge_ids(
    cycles: torch.Tensor, edges: torch.Tensor, num_nodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global edge id and orientation sign of every step of every walk.

    Parameters
    ----------
    cycles : torch.Tensor
        ``(C, K)`` walks padded with ``-1``.
    edges : torch.Tensor
        Canonical ``(2, m)`` edges, sorted lexicographically.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(C, K)`` edge ids (``-1`` on padding), and ``+1``/``-1`` where the
        walk goes up/down the edge (``0`` on padding).

    Raises
    ------
    ValueError
        If a walk steps along a pair of nodes that is not an edge.
    """
    width = cycles.size(1)
    lengths = (cycles >= 0).sum(1, keepdim=True)
    column = torch.arange(width).view(1, -1)
    valid = column < lengths
    following = (column + 1) % lengths.clamp(min=1)
    start = cycles
    end = cycles.gather(1, following)
    low = torch.minimum(start, end)[valid]
    high = torch.maximum(start, end)[valid]
    keys = edges[0] * num_nodes + edges[1]
    wanted = low * num_nodes + high
    position = torch.searchsorted(keys, wanted)
    found = position.clamp(max=max(keys.numel() - 1, 0))
    if wanted.numel() and not torch.equal(keys[found], wanted):
        raise ValueError("A cycle steps along a pair that is not an edge.")
    ids = torch.full(cycles.shape, -1, dtype=torch.long)
    ids[valid] = position
    signs = torch.zeros(cycles.shape, dtype=torch.long)
    signs[valid] = torch.where(start[valid] < end[valid], 1, -1)
    return ids, signs


def anchor_counts(cycles: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Cycles each vertex owns: a cycle is owned by its walk's first vertex.

    Parameters
    ----------
    cycles : torch.Tensor
        ``(C, K)`` walks padded with ``-1``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    torch.Tensor
        Owned cycles per vertex (for cell-weighted partitioning).
    """
    return torch.bincount(cycles[:, 0], minlength=num_nodes)


def edge_cycle_adjacency(
    ids: torch.Tensor, rows: torch.Tensor, num_edges: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary up-adjacency of some edges: the other edges of their cycles.

    Parameters
    ----------
    ids : torch.Tensor
        ``(C, K)`` edge ids of every cycle, ``-1`` on padding.
    rows : torch.Tensor
        Boolean mask of the edges whose neighbours are wanted.
    num_edges : int
        Number of edges.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Every distinct pair (neighbour edge, wanted edge), as two id
        vectors, each pair once however many cycles the two edges share.
    """
    wanted = (ids >= 0) & rows[ids.clamp(min=0)]
    touched = wanted.any(1)
    ids, wanted = ids[touched], wanted[touched]
    pairs = [torch.empty(0, dtype=torch.long)]
    for slot in range(ids.size(1)):
        block = ids[wanted[:, slot]]
        if block.numel() == 0:
            continue
        centre = block[:, slot].clone()
        block[:, slot] = -1  # an edge is not its own neighbour
        keep = block >= 0
        centre = centre.view(-1, 1).expand_as(block)[keep]
        pairs.append(block[keep] * num_edges + centre)
    pairs = torch.unique(torch.cat(pairs))
    return pairs // num_edges, pairs % num_edges


def build_cycle_shard(
    worker: int,
    edges: torch.Tensor,
    part: torch.Tensor,
    cycles: torch.Tensor,
) -> WorkerShard:
    """Cell-complex shard from a global list of 2-cells.

    The worker owns its core nodes, the edges whose lower endpoint is in its
    core, and the cycles whose walk starts in its core. The faces of its
    owned cells carry the selective lifting's signs. The binary edge
    up-adjacency rows of its owned edges come from every cycle that holds
    one of them, including cycles other workers own.

    Parameters
    ----------
    worker : int
        Worker id.
    edges : torch.Tensor
        Canonical global edges, sorted lexicographically.
    part : torch.Tensor
        Worker id of every node.
    cycles : torch.Tensor
        ``(C, K)`` global 2-cells as walks padded with ``-1``
        (``cycle_basis_cells``).

    Returns
    -------
    WorkerShard
        Owned cells, signed faces of ranks 1 and 2, and the adjacency pairs.
    """
    start = time.perf_counter()
    num_nodes = part.numel()
    num_edges = edges.size(1)
    in_core = part == worker
    core = in_core.nonzero().flatten()
    mine = part[edges[0]] == worker
    owned_edges = edges[:, mine].t().contiguous()
    column = torch.full((num_edges,), -1, dtype=torch.long)
    column[mine] = torch.arange(owned_edges.size(0))

    ids, signs = cycle_edge_ids(cycles, edges, num_nodes)
    own = part[cycles[:, 0]] == worker
    owned_cycles = cycles[own]

    # B_1: drop_one_faces lists every edge's higher endpoint, then its lower.
    faces_1, columns_1 = drop_one_faces(owned_edges)
    count = owned_edges.size(0)
    signs_1 = torch.cat([torch.ones(count), -torch.ones(count)])

    own_ids, own_signs = ids[own], signs[own]
    steps = own_ids >= 0
    faces_2 = edges[:, own_ids[steps]].t().contiguous()
    columns_2 = (
        torch.arange(owned_cycles.size(0)).view(-1, 1).expand_as(own_ids)
    )[steps]
    signs_2 = own_signs[steps].float()

    neighbour, centre = edge_cycle_adjacency(ids, mine, num_edges)
    adjacency = (edges[:, neighbour].t().contiguous(), column[centre])

    vertices = torch.cat(
        [owned_edges.flatten(), owned_cycles[owned_cycles >= 0], core]
    ).unique()
    halo = vertices[~in_core[vertices]]
    return WorkerShard(
        worker=worker,
        core=core,
        halo=halo,
        owned=[core.view(-1, 1), owned_edges, owned_cycles],
        lifted_counts=[vertices.numel(), count, owned_cycles.size(0)],
        lift_seconds=time.perf_counter() - start,
        domain="cell",
        faces={1: (faces_1, columns_1), 2: (faces_2, columns_2)},
        signs={1: signs_1, 2: signs_2},
        adjacency=adjacency,
    )
