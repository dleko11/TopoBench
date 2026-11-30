"""Ring (chordless cycle) lifting: enumeration and halo exactness."""

import itertools

import pytest
import torch

from topobench.distributed.halo import canonical_edges, partition_nodes
from topobench.distributed.rings import (
    chordless_rings,
    cliques,
    count_cliques,
    degree_rank,
    ring_edges,
    ring_keys,
    ring_lengths,
    worker_rings,
)


def random_graph(num_nodes, p, seed):
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.combinations(torch.arange(num_nodes), 2)
    keep = torch.rand(pairs.size(0), generator=generator) < p
    return canonical_edges(pairs[keep].t(), num_nodes)


def brute_force_rings(edges, num_nodes, max_length):
    """Vertex sets whose induced subgraph is a single cycle."""
    adjacent = set(map(tuple, edges.t().tolist()))
    found = set()
    for length in range(3, max_length + 1):
        for subset in itertools.combinations(range(num_nodes), length):
            inside = [
                pair
                for pair in itertools.combinations(subset, 2)
                if pair in adjacent
            ]
            if len(inside) != length:
                continue
            degree = dict.fromkeys(subset, 0)
            for a, b in inside:
                degree[a] += 1
                degree[b] += 1
            if any(d != 2 for d in degree.values()):
                continue
            seen, stack = {subset[0]}, [subset[0]]
            while stack:
                u = stack.pop()
                for a, b in inside:
                    for x, y in ((a, b), (b, a)):
                        if x == u and y not in seen:
                            seen.add(y)
                            stack.append(y)
            if len(seen) == length:
                found.add(subset)
    return found


@pytest.mark.parametrize("seed", range(12))
def test_rings_match_brute_force(seed):
    num_nodes = 7 + seed % 5
    edges = random_graph(num_nodes, 0.25 + 0.05 * (seed % 6), seed)
    rings, counts = chordless_rings(edges, num_nodes, 6, threads=2)
    keys = ring_keys(rings)
    assert len(keys) == len(set(keys)) == int(counts.sum())
    assert set(keys) == brute_force_rings(edges, num_nodes, 6)


def test_ring_rows_walk_the_cycle_from_the_owner():
    edges = random_graph(12, 0.35, 3)
    rank = degree_rank(edges, 12)
    rings, _ = chordless_rings(edges, 12, 5, threads=2)
    adjacent = set(map(tuple, edges.t().tolist()))
    pairs, owner = ring_edges(rings)
    assert all(tuple(pair) in adjacent for pair in pairs.tolist())
    assert torch.equal(torch.bincount(owner), ring_lengths(rings))
    for row in rings.tolist():
        cycle = [v for v in row if v >= 0]
        assert rank[cycle[0]] == rank[cycle].min()  # owner first
        assert rank[cycle[1]] < rank[cycle[-1]]  # one direction


@pytest.mark.parametrize(
    ("max_length", "num_parts", "method"),
    [(4, 2, "metis"), (4, 5, "random"), (5, 3, "metis"), (6, 4, "random")],
)
def test_halo_rings_are_exact_for_any_partition(max_length, num_parts, method):
    for seed in range(3):
        num_nodes = 60
        edges = random_graph(num_nodes, 0.08, seed)
        rank = degree_rank(edges, num_nodes)
        reference, _ = chordless_rings(edges, num_nodes, max_length)
        part = partition_nodes(
            edges, num_nodes, num_parts, method=method, seed=seed
        )
        found = []
        for worker in range(num_parts):
            rings, _ = worker_rings(
                edges, num_nodes, part, worker, max_length, rank, threads=2
            )
            owners = rings[:, 0]
            assert bool((part[owners] == worker).all())
            found.extend(ring_keys(rings))
        assert len(found) == len(set(found))  # every ring once
        assert set(found) == set(ring_keys(reference))


def test_halo_radius_bound_is_tight():
    """With ``K // 2 - 1`` hops a worker misses rings; with ``K // 2`` it does not."""
    num_nodes = 8
    cycle = torch.tensor([[i, (i + 1) % num_nodes] for i in range(num_nodes)])
    edges = canonical_edges(cycle.t(), num_nodes)
    rank = degree_rank(edges, num_nodes)
    owner = int(torch.argmin(rank))
    part = torch.ones(num_nodes, dtype=torch.long)
    part[owner] = 0  # the owner alone in worker 0's core
    found, _ = worker_rings(edges, num_nodes, part, 0, 8, rank)
    missed, _ = worker_rings(edges, num_nodes, part, 0, 8, rank, hops=3)
    assert found.size(0) == 1
    assert missed.size(0) == 0


@pytest.mark.parametrize(("seed", "size"), [(0, 3), (1, 4), (2, 4), (3, 5)])
def test_cliques_match_brute_force(seed, size):
    num_nodes = 14
    edges = random_graph(num_nodes, 0.45, seed)
    adjacent = set(map(tuple, edges.t().tolist()))
    expected = {
        subset
        for subset in itertools.combinations(range(num_nodes), size)
        if all(pair in adjacent for pair in itertools.combinations(subset, 2))
    }
    found, counts = cliques(edges, num_nodes, size, threads=2)
    rows = [tuple(row) for row in found.tolist()]
    assert len(rows) == len(set(rows)) == int(counts.sum())
    assert set(rows) == expected
    assert count_cliques(edges, num_nodes, size, threads=2) == len(expected)
    # ownership by lowest id: one owner per clique, found from 1-hop halos
    by_id, _ = cliques(edges, num_nodes, size, rank=torch.arange(num_nodes))
    assert {tuple(r) for r in by_id.tolist()} == expected
