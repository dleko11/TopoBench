"""CWN on ring complexes: halo-distributed forward equals TopoBench's full graph."""

import pytest
import torch

from topobench.distributed.cwn import (
    CWNNodeClassifier,
    align_cells,
    build_ring_reference_batch,
    cast_ring_batch,
    cwn_distributed_stages,
    cwn_reference_stages,
    ring_reference_cells,
)
from topobench.distributed.encoder_first import EncoderFirst
from topobench.distributed.halo import (
    build_halo_plan,
    canonical_edges,
    cell_scale,
    lift_input_features,
    partition_nodes,
)
from topobench.distributed.operators import CommLog
from topobench.distributed.scn import RANKS


def small_graph(num_nodes=40, p=0.12, features=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.combinations(torch.arange(num_nodes), 2)
    keep = torch.rand(pairs.size(0), generator=generator) < p
    edges = canonical_edges(pairs[keep].t(), num_nodes)
    edge_index = torch.cat([edges, edges.flip(0)], dim=1)
    # 1/256 grid: float32 feature lifting is exact in any summation order
    x = (
        torch.round(
            torch.randn(num_nodes, features, generator=generator) * 256
        )
        / 256
    )
    y = torch.randint(0, 3, (num_nodes,), generator=generator)
    return x, edge_index, y


def model_and_reference(x, edge_index, y, max_length, seed=0):
    torch.manual_seed(seed)
    model = CWNNodeClassifier(x.size(1), 8, 3, n_layers=2).double().eval()
    batch = cast_ring_batch(
        build_ring_reference_batch(x, edge_index, y, max_length, threads=2),
        torch.float64,
    )
    return model, batch


def test_ring_lifting_projection_sum_is_twice_the_vertex_sum():
    x, edge_index, y = small_graph()
    batch = build_ring_reference_batch(x, edge_index, y, 5, threads=2)
    rings = batch.ring_vertices
    padded = torch.cat([x, torch.zeros(1, x.size(1))])
    index = torch.where(rings < 0, x.size(0), rings)
    assert rings.size(0) > 0
    assert torch.allclose(batch.x_2, 2 * padded[index].sum(1))


@pytest.mark.parametrize(
    ("max_length", "num_parts", "method"),
    [(4, 1, "metis"), (4, 3, "metis"), (5, 4, "random"), (6, 3, "random")],
)
def test_distributed_cwn_matches_full_graph(max_length, num_parts, method):
    x, edge_index, y = small_graph(seed=max_length)
    model, batch = model_and_reference(x, edge_index, y, max_length)
    reference = cwn_reference_stages(model, batch)
    part = partition_nodes(edge_index, x.size(0), num_parts, method=method)
    plan = build_halo_plan(
        edge_index, x.size(0), part, domain="cell", max_length=max_length
    )
    features = [f.double() for f in lift_input_features(plan, x)]
    stages = cwn_distributed_stages(model, plan, features, CommLog())
    alignment = align_cells(
        [plan.cells(r) for r in RANKS],
        ring_reference_cells(batch),
        x.size(0),
    )
    for name, value in stages.items():
        rank = 0 if name == "logits" else int(name.rsplit("_", 1)[1])
        expected = reference[name][alignment[rank]]
        assert (value - expected).abs().max() < 1e-10, name


def test_distributed_cwn_gradients_match_full_graph():
    x, edge_index, y = small_graph(seed=7)
    model, batch = model_and_reference(x, edge_index, y, 5, seed=1)
    model.zero_grad()
    full = model(batch.clone())["logits"]
    torch.nn.functional.cross_entropy(full, y).backward()
    expected = {n: p.grad.clone() for n, p in model.named_parameters()}

    part = partition_nodes(edge_index, x.size(0), 3, method="metis")
    plan = build_halo_plan(
        edge_index, x.size(0), part, domain="cell", max_length=5
    )
    features = [f.double() for f in lift_input_features(plan, x)]
    model.zero_grad()
    logits = cwn_distributed_stages(
        model, plan, features, CommLog(), grad=True
    )["logits"]
    nodes = plan.cells(0)[:, 0]
    torch.nn.functional.cross_entropy(logits, y[nodes]).backward()
    for name, parameter in model.named_parameters():
        assert (parameter.grad - expected[name]).abs().max() < 1e-10, name


def test_encoder_first_on_rings_matches_lifted_encoder():
    x, edge_index, y = small_graph(seed=3)
    model, batch = model_and_reference(x, edge_index, y, 5, seed=2)
    reference = cwn_reference_stages(model, batch)
    cells = ring_reference_cells(batch)
    encoder = EncoderFirst(
        model,
        x.double(),
        cells,
        torch.float64,
        scales=[cell_scale(rank, "cell") for rank in RANKS],
    )
    for rank in RANKS:
        got = encoder.encode(rank)
        assert (got - reference[f"encoder/x_{rank}"]).abs().max() < 1e-10
