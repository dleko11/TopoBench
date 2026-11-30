"""Ring lifting: 2-cells on the chordless cycles of a graph (CWN's rings)."""

import torch
import torch_geometric

from topobench.data.utils.utils import get_complex_connectivity_from_incidences
from topobench.distributed.halo import canonical_edges
from topobench.distributed.rings import chordless_rings, ring_edges
from topobench.transforms.liftings.graph2cell.base import Graph2CellLifting


class CellRingLifting(Graph2CellLifting):
    r"""Lift graphs to cell complexes whose 2-cells are the rings.

    A ring is a chordless (induced) cycle of length ``3..max_cell_length``,
    as in CW Networks (Bodnar et al., 2021). Unlike a cycle basis, the set of
    rings is fixed by local structure: each ring lies within
    ``max_cell_length // 2`` hops of any of its vertices and contains no
    other choice. Partitioned lifting with a halo of that radius therefore
    reproduces it exactly (see ``topobench.distributed.rings``).

    Edges are numbered in lexicographic order; rings are grouped by their
    lowest-ranked vertex (degree order). Incidences are signed by orientation
    like ``CellCycleLiftingFast``.

    Parameters
    ----------
    max_cell_length : int, optional
        Longest ring. Default is 4 (triangles and squares).
    threads : int, optional
        Threads of the enumeration kernel (default: all CPUs).
    **kwargs : optional
        Additional arguments for the class.
    """

    def __init__(self, max_cell_length=4, threads=None, **kwargs):
        super().__init__(**kwargs)
        self.complex_dim = 2
        self.max_cell_length = max_cell_length
        self.threads = threads

    def lift_topology(self, data: torch_geometric.data.Data) -> dict:
        r"""Find the rings of a graph and lift them to 2-cells.

        Parameters
        ----------
        data : torch_geometric.data.Data
            The input data to be lifted.

        Returns
        -------
        dict
            The lifted topology.
        """
        num_nodes = data.num_nodes
        edges = canonical_edges(data.edge_index, num_nodes)
        num_edges = edges.size(1)
        rings, _ = chordless_rings(
            edges, num_nodes, self.max_cell_length, threads=self.threads
        )
        num_cells = rings.size(0)

        columns = torch.arange(num_edges)
        incidences = {
            0: torch.sparse_coo_tensor(size=(0, num_nodes)).coalesce(),
            1: torch.sparse_coo_tensor(
                torch.stack(
                    [torch.cat([edges[0], edges[1]]), columns.repeat(2)]
                ),
                torch.cat([-torch.ones(num_edges), torch.ones(num_edges)]),
                size=(num_nodes, num_edges),
            ).coalesce(),
        }
        pairs, owner = ring_edges(rings)
        keys = edges[0] * num_nodes + edges[1]
        rows = torch.searchsorted(keys, pairs[:, 0] * num_nodes + pairs[:, 1])
        # Orientation: +1 where the walk goes from the smaller vertex.
        lengths = (rings >= 0).sum(1)
        width = rings.size(1)
        position = torch.arange(width).view(1, -1)
        valid = position < lengths.view(-1, 1)
        u = rings[valid]
        signs = torch.where(
            u == pairs[:, 0], torch.ones(u.numel()), -torch.ones(u.numel())
        )
        incidences[2] = torch.sparse_coo_tensor(
            torch.stack([rows, owner]),
            signs,
            size=(num_edges, num_cells),
        ).coalesce()

        lifted_topology = get_complex_connectivity_from_incidences(
            incidences,
            [num_nodes, num_edges, num_cells],
            self.complex_dim,
            neighborhoods=self.neighborhoods,
            signed=False,
        )
        lifted_topology["x_0"] = data.x
        lifted_topology["ring_vertices"] = rings
        return lifted_topology
