"""Cycle-basis shards rebuild TopoBench's ``CellCycleLiftingSelective`` exactly."""

import pytest
import torch

from topobench.distributed.cwn import build_cycle_reference_batch
from topobench.distributed.cycles import (
    anchor_counts,
    build_cycle_shard,
    cycle_basis_cells,
)
from topobench.distributed.halo import canonical_edges, partition_nodes


def _graph(num_nodes=40, p=0.15, seed=0):
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.combinations(torch.arange(num_nodes), 2)
    keep = torch.rand(pairs.size(0), generator=generator) < p
    edges = canonical_edges(pairs[keep].t(), num_nodes)
    x = torch.randn(num_nodes, 3, generator=generator)
    y = torch.randint(0, 2, (num_nodes,), generator=generator)
    return x, edges, y


def _dense(indices, values, shape):
    out = torch.zeros(shape, dtype=torch.float64)
    out.index_put_(tuple(indices), values.double(), accumulate=True)
    return out


@pytest.mark.parametrize(
    ("max_length", "num_parts", "seed"),
    [(9, 1, 0), (9, 3, 1), (5, 4, 2), (None, 3, 3)],
)
def test_shards_rebuild_the_selective_lifting(max_length, num_parts, seed):
    x, edges, y = _graph(seed=seed)
    num_nodes = x.size(0)
    # Shuffled orientation and order: the basis follows the edge order.
    order = torch.randperm(
        2 * edges.size(1), generator=torch.Generator().manual_seed(seed)
    )
    edge_index = torch.cat([edges, edges.flip(0)], dim=1)[:, order]
    batch = build_cycle_reference_batch(x, edge_index, y, max_length, None)
    cycles = cycle_basis_cells(edge_index, num_nodes, max_length)
    assert cycles.size(0) == batch.incidence_2.size(1) > 0
    if max_length is not None:
        assert cycles.size(1) == max_length

    part = partition_nodes(
        edge_index, num_nodes, num_parts, method="random", seed=seed
    )
    num_edges = edges.size(1)
    keys = edges[0] * num_nodes + edges[1]
    b1 = torch.zeros(num_nodes, num_edges, dtype=torch.float64)
    b2 = torch.zeros(num_edges, cycles.size(0), dtype=torch.float64)
    adjacency = torch.zeros(num_edges, num_edges, dtype=torch.float64)
    owned_cycles = 0
    for worker in range(num_parts):
        shard = build_cycle_shard(worker, edges, part, cycles)
        nodes, owned_edges, rings = shard.owned
        edge_ids = torch.searchsorted(
            keys, owned_edges[:, 0] * num_nodes + owned_edges[:, 1]
        )
        # Global id of each owned cycle: owned cycles keep the global order.
        own = part[cycles[:, 0]] == worker
        cycle_ids = own.nonzero().flatten()
        assert torch.equal(rings, cycles[own])
        owned_cycles += rings.size(0)

        faces, columns = shard.faces[1]
        b1 += _dense(
            torch.stack([faces[:, 0], edge_ids[columns]]),
            shard.signs[1],
            b1.shape,
        )
        faces, columns = shard.faces[2]
        face_ids = torch.searchsorted(
            keys, faces[:, 0] * num_nodes + faces[:, 1]
        )
        b2 += _dense(
            torch.stack([face_ids, cycle_ids[columns]]),
            shard.signs[2],
            b2.shape,
        )
        faces, columns = shard.adjacency
        face_ids = torch.searchsorted(
            keys, faces[:, 0] * num_nodes + faces[:, 1]
        )
        adjacency += _dense(
            torch.stack([face_ids, edge_ids[columns]]),
            torch.ones(face_ids.numel()),
            adjacency.shape,
        )
        assert set(shard.halo.tolist()).isdisjoint(nodes.flatten().tolist())

    assert owned_cycles == cycles.size(0)
    assert torch.equal(b1, batch.incidence_1.to_dense().double())
    assert torch.equal(b2, batch.incidence_2.to_dense().double())
    assert torch.equal(adjacency, batch.adjacency_1.to_dense().double())
    counts = anchor_counts(cycles, num_nodes)
    assert int(counts.sum()) == cycles.size(0)


def test_selective_adjacency_is_binary_not_counted():
    """On a theta graph (three 2-paths between nodes 0 and 1) any two basis
    cycles share a whole path, so two of their edges lie in two common
    cycles: the counted ``|B_2||B_2|^T`` gives 2 there, the selective
    lifting 1."""
    edges = torch.tensor([[0, 0, 0, 1, 1, 1], [2, 3, 4, 2, 3, 4]])
    edges = canonical_edges(edges, 5)
    edge_index = torch.cat([edges, edges.flip(0)], dim=1)
    x = torch.randn(5, 2)
    y = torch.zeros(5, dtype=torch.long)
    batch = build_cycle_reference_batch(x, edge_index, y, 9, None)
    counted = batch.incidence_2.to_dense().abs()
    counted = counted @ counted.t()
    counted.fill_diagonal_(0)
    binary = batch.adjacency_1.to_dense()
    assert torch.equal(binary, (counted > 0).to(binary.dtype))
    assert bool((counted > 1).any())  # the two definitions differ here
