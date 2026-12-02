"""SCCNN (sccnn_custom): halo-distributed forward equals TopoBench's full graph."""

import pytest
import torch

from topobench.distributed.cwn import align_cells
from topobench.distributed.halo import (
    build_halo_plan,
    canonical_edges,
    lift_input_features,
    partition_nodes,
)
from topobench.distributed.operators import CommLog
from topobench.distributed.sccnn import (
    SCCNNNodeClassifier,
    build_clique_reference_batch,
    cast_clique_batch,
    clique_reference_cells,
    sccnn_distributed_stages,
    sccnn_reference_stages,
)
from topobench.distributed.scn import RANKS


def dense_graph(num_nodes=30, p=0.3, features=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.combinations(torch.arange(num_nodes), 2)
    keep = torch.rand(pairs.size(0), generator=generator) < p
    edges = canonical_edges(pairs[keep].t(), num_nodes)
    edge_index = torch.cat([edges, edges.flip(0)], dim=1)
    x = (
        torch.round(
            torch.randn(num_nodes, features, generator=generator) * 256
        )
        / 256
    )
    y = torch.randint(0, 3, (num_nodes,), generator=generator)
    return x, edge_index, y


def setup(complex_dim, seed=0, **model_args):
    x, edge_index, y = dense_graph(seed=seed)
    torch.manual_seed(seed)
    model = SCCNNNodeClassifier(x.size(1), 6, 3, **model_args).double().eval()
    batch = cast_clique_batch(
        build_clique_reference_batch(x, edge_index, y, complex_dim),
        torch.float64,
    )
    if complex_dim == 3:
        assert batch.incidence_3.size(1) > 0, "test graph needs tetrahedra"
    return x, edge_index, y, model, batch


@pytest.mark.parametrize(
    ("complex_dim", "num_parts", "method"),
    [(2, 3, "metis"), (3, 1, "metis"), (3, 3, "metis"), (3, 5, "random")],
)
def test_distributed_sccnn_matches_full_graph(complex_dim, num_parts, method):
    x, edge_index, y, model, batch = setup(complex_dim)
    reference = sccnn_reference_stages(model, batch)
    part = partition_nodes(edge_index, x.size(0), num_parts, method=method)
    plan = build_halo_plan(edge_index, x.size(0), part, complex_dim)
    features = [f.double() for f in lift_input_features(plan, x, ranks=RANKS)]
    stages = sccnn_distributed_stages(model, plan, features, CommLog())
    alignment = align_cells(
        [plan.cells(r) for r in range(complex_dim + 1)],
        clique_reference_cells(batch),
        x.size(0),
    )
    for name, value in stages.items():
        rank = 0 if name == "logits" else int(name.rsplit("_", 1)[1])
        expected = reference[name][alignment[rank]]
        assert (value - expected).abs().max() < 1e-10, name


def test_tetrahedra_change_the_output():
    """With B_3 the triangle filters see tetrahedra: dims 2 and 3 differ."""
    x, edge_index, y, model, batch3 = setup(3)
    _, _, _, _, batch2 = setup(2)
    out3 = sccnn_reference_stages(model, batch3)["logits"]
    out2 = sccnn_reference_stages(model, batch2)["logits"]
    assert (out3 - out2).abs().max() > 1e-6


def test_higher_order_filters_and_layers_match_full_graph():
    """Second-order filters over two layers (the Horner sums have two terms)."""
    x, edge_index, y, model, batch = setup(3, conv_order=2, n_layers=2)
    reference = sccnn_reference_stages(model, batch)
    part = partition_nodes(edge_index, x.size(0), 3, method="metis")
    plan = build_halo_plan(edge_index, x.size(0), part, 3)
    features = [f.double() for f in lift_input_features(plan, x, ranks=RANKS)]
    stages = sccnn_distributed_stages(model, plan, features, CommLog())
    alignment = align_cells(
        [plan.cells(r) for r in range(4)],
        clique_reference_cells(batch),
        x.size(0),
    )
    assert "layer1/x_2" in stages
    for name, value in stages.items():
        rank = 0 if name == "logits" else int(name.rsplit("_", 1)[1])
        expected = reference[name][alignment[rank]]
        scale = max(expected.abs().max().item(), 1.0)
        assert (value - expected).abs().max() < 1e-10 * scale, name


@pytest.mark.parametrize("model_args", [{}, {"conv_order": 2, "n_layers": 2}])
def test_distributed_sccnn_gradients_match_full_graph(model_args):
    x, edge_index, y, model, batch = setup(3, seed=1, **model_args)
    model.train()
    model.zero_grad()
    full = model(batch.clone())["logits"]
    torch.nn.functional.cross_entropy(full, y).backward()
    expected = {n: p.grad.clone() for n, p in model.named_parameters()}

    part = partition_nodes(edge_index, x.size(0), 4, method="metis")
    plan = build_halo_plan(edge_index, x.size(0), part, 3)
    features = [f.double() for f in lift_input_features(plan, x, ranks=RANKS)]
    model.zero_grad()
    logits = sccnn_distributed_stages(
        model, plan, features, CommLog(), grad=True
    )["logits"]
    nodes = plan.cells(0)[:, 0]
    torch.nn.functional.cross_entropy(logits, y[nodes]).backward()
    for name, parameter in model.named_parameters():
        if expected[name] is None:
            continue
        assert (parameter.grad - expected[name]).abs().max() < 1e-10, name


@pytest.mark.parametrize("model_args", [{}, {"conv_order": 2}])
def test_output_channel_groups_match_one_group(monkeypatch, model_args):
    """The layer in 4 groups of output channels: same output and gradients."""
    import topobench.distributed.sccnn as sccnn

    x, edge_index, y, model, batch = setup(3, seed=1, **model_args)
    model.train()
    part = partition_nodes(edge_index, x.size(0), 3, method="metis")
    plan = build_halo_plan(edge_index, x.size(0), part, 3)
    features = [f.double() for f in lift_input_features(plan, x, ranks=RANKS)]
    nodes = plan.cells(0)[:, 0]
    results = []
    for groups in (1, 4):
        monkeypatch.setattr(sccnn, "output_groups", lambda *a, g=groups: g)
        model.zero_grad()
        stages = sccnn_distributed_stages(
            model, plan, features, CommLog(), grad=True
        )
        loss = torch.nn.functional.cross_entropy(stages["logits"], y[nodes])
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        results.append(({k: v.detach() for k, v in stages.items()}, grads))
    (stages_1, grads_1), (stages_4, grads_4) = results
    for name, value in stages_1.items():
        assert (stages_4[name] - value).abs().max() < 1e-12, name
    for name, grad in grads_1.items():
        assert (grads_4[name] - grad).abs().max() < 1e-12, name
