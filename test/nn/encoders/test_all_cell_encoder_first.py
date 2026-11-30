"""Encoder-first encoding must equal encoding the ProjectionSum-lifted features."""

import copy

import networkx as nx
import pytest
import torch
from torch_geometric.data import Data

from topobench.nn.encoders.all_cell_encoder import AllCellFeatureEncoder
from topobench.transforms.liftings.graph2cell.ring_lifting import (
    CellRingLifting,
)
from topobench.transforms.liftings.graph2simplicial.clique_lifting import (
    SimplicialCliqueLiftingSelective,
)


def _lifting(kind):
    if kind.startswith("rings"):
        return CellRingLifting(
            max_cell_length=int(kind[-1]),
            threads=2,
            feature_lifting="ProjectionSum",
            neighborhoods=["up_adjacency-1", "down_incidence-2"],
        )
    return SimplicialCliqueLiftingSelective(
        complex_dim=int(kind[-1]),
        signed=False,
        feature_lifting="ProjectionSum",
        neighborhoods=["incidence-1", "incidence-2"],
    )


def _union_batch(seed, kind="clique2"):
    """Two disjoint random graphs lifted together, with graph ids."""
    sizes = (14, 11)
    p = 0.45 if kind.startswith("clique") else 0.3  # sparser: longer rings
    graphs = [
        nx.gnp_random_graph(n, p, seed=seed + i) for i, n in enumerate(sizes)
    ]
    edges, offset, batch = [], 0, []
    for graph_id, graph in enumerate(graphs):
        edges += [(a + offset, b + offset) for a, b in graph.edges()]
        batch += [graph_id] * graph.number_of_nodes()
        offset += graph.number_of_nodes()
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(-3, 4, (offset, 5), generator=generator).float()
    data = _lifting(kind)(Data(x=x, edge_index=edge_index))
    batch_0 = torch.tensor(batch)
    incidence_1 = data.incidence_1.coalesce()
    rows, cols = incidence_1.indices()
    batch_1 = torch.zeros(incidence_1.size(1), dtype=torch.long)
    batch_1[cols] = batch_0[rows]
    incidence_2 = data.incidence_2.coalesce()
    rows2, cols2 = incidence_2.indices()
    batch_2 = torch.zeros(incidence_2.size(1), dtype=torch.long)
    batch_2[cols2] = batch_1[rows2]
    for rank, vector in enumerate((batch_0, batch_1, batch_2)):
        data[f"batch_{rank}"] = vector
        data[f"x_{rank}"] = data[f"x_{rank}"].double()
    for rank in (1, 2):
        data[f"incidence_{rank}"] = data[f"incidence_{rank}"].double()
    return data


@pytest.mark.parametrize(
    ("seed", "kind"),
    [
        (0, "clique2"),
        (1, "clique2"),
        (2, "clique2"),
        (0, "clique3"),
        (0, "rings4"),
        (1, "rings5"),
        (2, "rings6"),
    ],
)
def test_encoder_first_matches_lifted_encoding(seed, kind):
    data = _union_batch(seed, kind)
    assert data.incidence_2.size(1) > 0, "test graph needs 2-cells"
    if kind.startswith("rings"):
        lengths = (data.ring_vertices >= 0).sum(1)
        assert int(lengths.max()) > 3, (
            "test graph needs rings beyond triangles"
        )
    torch.manual_seed(seed)
    standard = AllCellFeatureEncoder(
        in_channels=[5, 5, 5], out_channels=4, selected_dimensions=[0, 1, 2]
    ).double()
    with torch.no_grad():
        for parameter in standard.parameters():
            parameter.normal_()
    first = copy.deepcopy(standard)
    first.encoder_first = True

    expected = standard(data.clone())
    lean = data.clone()
    del lean.x_1, lean.x_2, lean.batch_1, lean.batch_2
    actual = first(lean)

    loss_expected = sum((expected[f"x_{r}"] ** 2).sum() for r in range(3))
    loss_actual = sum((actual[f"x_{r}"] ** 2).sum() for r in range(3))
    loss_expected.backward()
    loss_actual.backward()
    for rank in range(3):
        torch.testing.assert_close(
            actual[f"x_{rank}"], expected[f"x_{rank}"], rtol=0, atol=1e-9
        )
    for (name, a), b in zip(
        standard.named_parameters(), first.parameters(), strict=True
    ):
        torch.testing.assert_close(
            b.grad, a.grad, rtol=1e-9, atol=1e-9, msg=name
        )
