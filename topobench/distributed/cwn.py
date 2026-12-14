"""CWN node classifier on ring complexes: reference and owner-partitioned forward.

TopoBench's CWN (topomodelx) updates edge states only. Per layer,

    x_1 <- ELU(W_u (ELU(A_up x_1 W_a) + ELU(B_2 x_2 W_c) + ELU(B_1^T x_0 W_b)))

with ``A_up`` the off-diagonal part of ``|B_2||B_2|^T`` (edges sharing a
ring, counted). Every product factors through the unsigned incidences, so
the distributed forward needs only the boundary operators' ``expand`` (pull
ghost nodes), ``fold`` (push ring sums to edge owners) and ``up`` minus
``up_diagonal`` for ``A_up``. Encoder, wrapper residuals and the
``PropagateSignalDown`` readout are shared with SCN.

On TopoBench's cycle basis (``CellCycleLiftingSelective``) the incidences
are signed and ``A_up`` is binary (edges sharing at least one cycle); the
plan then carries signed boundary operators and ``A_up`` as an operator of
its own (``topobench.distributed.cycles``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from topomodelx.nn.cell.cwn import CWN
from torch_geometric.data import Data

from topobench.distributed.halo import HaloPlan, cell_keys
from topobench.distributed.operators import (
    CommLog,
    DistributedBoundaryOperator,
    distributed_graph_norm,
)
from topobench.distributed.scn import (
    RANKS,
    Stages,
    batch_vectors,
    encode_inputs,
    wrap_and_read_out,
)
from topobench.nn.encoders.all_cell_encoder import AllCellFeatureEncoder
from topobench.nn.readouts.propagate_signal_down import PropagateSignalDown
from topobench.nn.wrappers.cell.cwn_wrapper import CWNWrapper
from topobench.transforms.liftings.graph2cell.ring_lifting import (
    CellRingLifting,
)


class CWNNodeClassifier(torch.nn.Module):
    """CWN with the submodules and forward of ``TBModel`` (configs/model/cell/cwn.yaml).

    Parameters
    ----------
    in_channels : int
        Input feature dimension, shared by all ranks under ``ProjectionSum``.
    hidden_channels : int
        Hidden dimension.
    num_classes : int
        Number of classes (labels for multilabel tasks).
    n_layers : int
        Number of CWN layers.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        n_layers: int,
    ) -> None:
        super().__init__()
        self.feature_encoder = AllCellFeatureEncoder(
            in_channels=[in_channels] * len(RANKS),
            out_channels=hidden_channels,
            proj_dropout=0.0,
            selected_dimensions=list(RANKS),
        )
        self.backbone = CWNWrapper(
            CWN(
                hidden_channels,
                hidden_channels,
                hidden_channels,
                hid_channels=hidden_channels,
                n_layers=n_layers,
            ),
            out_channels=hidden_channels,
            num_cell_dimensions=len(RANKS),
        )
        self.readout = PropagateSignalDown(
            readout_name="PropagateSignalDown",
            num_cell_dimensions=len(RANKS),
            hidden_dim=hidden_channels,
            out_channels=num_classes,
            task_level="node",
            pooling_type="sum",
        )

    def forward(self, batch: Data) -> dict:
        """Run the same three steps as ``TBModel.forward``.

        Parameters
        ----------
        batch : Data
            Lifted batch; the encoder overwrites its ``x_i`` in place.

        Returns
        -------
        dict
            Model output with ``logits``.
        """
        model_out = self.feature_encoder(batch)
        model_out = self.backbone(model_out)
        return self.readout(model_out=model_out, batch=batch)


def build_ring_reference_batch(
    x_0: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    max_length: int,
    threads: int | None = None,
    feature_lifting: str | None = "ProjectionSum",
) -> Data:
    """Lift the whole graph with ``CellRingLifting``.

    Parameters
    ----------
    x_0 : torch.Tensor
        Node features.
    edge_index : torch.Tensor
        Undirected edge index.
    y : torch.Tensor
        Node labels.
    max_length : int
        Longest ring.
    threads : int, optional
        Enumeration threads.
    feature_lifting : str or None, optional
        ``"ProjectionSum"``, or ``None`` for node features only.

    Returns
    -------
    Data
        Lifted full-graph batch with ``batch_i`` vectors.
    """
    lifting = CellRingLifting(
        max_cell_length=max_length,
        threads=threads,
        feature_lifting=feature_lifting,
        neighborhoods=["up_adjacency-1", "down_incidence-2"],
    )
    batch = lifting(Data(x=x_0, edge_index=edge_index, y=y))
    if "x_0" not in batch:
        batch["x_0"] = x_0
    return batch_vectors(batch)


def build_cycle_reference_batch(
    x_0: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    max_length: int | None,
    feature_lifting: str | None = "ProjectionSum",
) -> Data:
    """Lift the whole graph with ``CellCycleLiftingSelective`` (Cluster-TNN's CWN).

    Parameters
    ----------
    x_0 : torch.Tensor
        Node features.
    edge_index : torch.Tensor
        Undirected edge index (its order fixes the cycle basis).
    y : torch.Tensor
        Node labels.
    max_length : int or None
        Longest cycle kept (``max_cell_length``).
    feature_lifting : str or None, optional
        ``"ProjectionSum"``, or ``None`` for node features only.

    Returns
    -------
    Data
        Lifted full-graph batch with ``batch_i`` vectors.
    """
    from topobench.transforms.liftings.graph2cell.cycle_lifting import (
        CellCycleLiftingSelective,
    )

    lifting = CellCycleLiftingSelective(
        max_cell_length=max_length,
        adjacency_strategy="pairs",
        feature_lifting=feature_lifting,
        neighborhoods=["up_adjacency-1", "down_incidence-2"],
    )
    batch = lifting(Data(x=x_0, edge_index=edge_index, y=y))
    if "x_0" not in batch:
        batch["x_0"] = x_0
    return batch_vectors(batch)


def cast_ring_batch(batch: Data, dtype: torch.dtype) -> Data:
    """Cast features and the matrices CWN and the readout use.

    Parameters
    ----------
    batch : Data
        Lifted batch.
    dtype : torch.dtype
        Target floating dtype.

    Returns
    -------
    Data
        The same batch, modified in place.
    """
    for rank in RANKS:
        if f"x_{rank}" in batch:
            batch[f"x_{rank}"] = batch[f"x_{rank}"].to(dtype)
    for key in ("incidence_1", "incidence_2", "adjacency_1"):
        batch[key] = batch[key].to(dtype)
    return batch


def ring_reference_cells(batch: Data) -> list[torch.Tensor]:
    """Vertex rows of the reference cells, in reference row order.

    Parameters
    ----------
    batch : Data
        Batch lifted by ``build_ring_reference_batch``.

    Returns
    -------
    list[torch.Tensor]
        Nodes, edges (sorted pairs) and rings (padded walks).
    """
    incidence = batch.incidence_1.coalesce()
    rows, cols = incidence.indices()
    order = torch.argsort(cols * incidence.size(0) + rows)
    edges = rows[order].view(-1, 2)
    return [
        torch.arange(batch.x_0.size(0)).view(-1, 1),
        edges,
        batch.ring_vertices,
    ]


def cwn_forward(
    model, features, boundary, graph_norm, encode=None, keep_stages=True
) -> dict:
    """Run CWN's encoder, layers, wrapper and readout on partitioned signals.

    Parameters
    ----------
    model : CWNNodeClassifier
        Model whose trained modules are reused.
    features : list[torch.Tensor] or None
        Input features per rank (unused when ``encode`` is given).
    boundary : dict
        Boundary operators for ranks 1 and 2 (``expand``, ``fold``, ``up``,
        ``up_diagonal``), and optionally ``"adjacency"``, an explicit edge
        up-adjacency used through ``expand`` (cycle-basis complexes, whose
        adjacency is binary).
    graph_norm : callable or None
        ``graph_norm(norm_module, x, rank)`` with whole-graph statistics.
    encode : callable, optional
        ``encode(rank)`` returning the encoder output for that rank.
    keep_stages : bool, optional
        Return every stage; otherwise only ``logits``.

    Returns
    -------
    dict
        Stage name to tensor.
    """
    encoded = encode_inputs(model, features, graph_norm, encode)
    stages = Stages(keep_stages)
    for rank in RANKS:
        stages[f"encoder/x_{rank}"] = encoded[rank]
    network = model.backbone.backbone
    x_0 = F.elu(network.proj_0(encoded[0]))
    x_1 = F.elu(network.proj_1(encoded[1]))
    x_2 = F.elu(network.proj_2(encoded[2]))
    adjacency = boundary.get("adjacency")
    if adjacency is None:  # A_up from B_2: off-diagonal of |B_2||B_2|^T
        shared = boundary[2].up_diagonal().unsqueeze(1).to(x_1.dtype)
    for index, layer in enumerate(network.layers):
        first, second = layer.conv_1_to_1, layer.conv_0_to_1
        convs = (first.conv_1_to_1, first.conv_2_to_1, second.conv_0_to_1)
        for conv in convs:
            if conv.att or conv.aggr_norm or conv.update_func is not None:
                raise NotImplementedError("Only plain sum convolutions.")
        message = x_1 @ first.conv_1_to_1.weight
        if adjacency is None:
            x_up = F.elu(boundary[2].up(message) - shared * message)
        else:
            x_up = F.elu(adjacency.expand(message))
        x_cob = F.elu(boundary[2].fold(x_2 @ first.conv_2_to_1.weight))
        x_bnd = F.elu(boundary[1].expand(x_0 @ second.conv_0_to_1.weight))
        x_1 = layer.update_fn(layer.aggregate_fn(x_up + x_cob, x_bnd), x_1)
        stages[f"layer{index}/x_1"] = x_1
    x = [x_0, x_1, x_2]
    del x_0, x_1, x_2  # the readout releases each entry once used
    return wrap_and_read_out(model, x, encoded, boundary, stages)


def cwn_reference_stages(model: CWNNodeClassifier, batch: Data) -> dict:
    """Run the real TopoBench forward on the full lifted graph.

    Parameters
    ----------
    model : CWNNodeClassifier
        Model in eval mode.
    batch : Data
        Lifted full-graph batch (left unchanged).

    Returns
    -------
    dict
        Stage name to tensor in reference row order.
    """
    batch = batch.clone()
    layer_outputs = []
    hooks = [
        layer.register_forward_hook(
            lambda _module, _inputs, output: layer_outputs.append(output)
        )
        for layer in model.backbone.backbone.layers
    ]
    try:
        with torch.no_grad():
            encoded = model.feature_encoder(batch)
            stages = {
                f"encoder/x_{r}": encoded[f"x_{r}"].clone() for r in RANKS
            }
            model_out = model.backbone(encoded)
            for index, output in enumerate(layer_outputs):
                stages[f"layer{index}/x_1"] = output
            for rank in RANKS:
                stages[f"backbone/x_{rank}"] = model_out[f"x_{rank}"].clone()
            model_out = model.readout(model_out=model_out, batch=encoded)
    finally:
        for hook in hooks:
            hook.remove()
    stages["readout/x_1"] = model_out["x_1"]
    stages["readout/x_0"] = model_out["x_0"]
    stages["logits"] = model_out["logits"]
    return stages


def cwn_distributed_stages(
    model: CWNNodeClassifier,
    plan: HaloPlan,
    features: list[torch.Tensor],
    comm: CommLog,
    grad: bool = False,
) -> dict:
    """Run CWN across simulated workers, exchanging only ghost values.

    Parameters
    ----------
    model : CWNNodeClassifier
        Model.
    plan : HaloPlan
        Owner-partitioned ring complex.
    features : list[torch.Tensor]
        Owner-major input features per rank.
    comm : CommLog
        Communication log.
    grad : bool, optional
        Record autograd.

    Returns
    -------
    dict
        Stage name to tensor in owner-major row order.
    """
    dtype, device = features[0].dtype, features[0].device
    comm.phase = "setup"
    boundary = {
        rank: DistributedBoundaryOperator(
            plan.incidences[rank], comm, f"B{rank}", dtype, device
        )
        for rank in (1, 2)
    }
    comm.phase = "forward"

    def graph_norm(norm, x, rank):
        return distributed_graph_norm(
            norm, x, plan.offsets[rank], comm, f"encoder{rank}.graphnorm"
        )

    with torch.set_grad_enabled(grad):
        return cwn_forward(model, features, boundary, graph_norm)


def align_cells(
    owned: list[torch.Tensor], reference: list[torch.Tensor], num_nodes: int
) -> list[torch.Tensor]:
    """Map owner-major rows to reference rows by vertex set; check equality.

    Parameters
    ----------
    owned : list[torch.Tensor]
        Owner-major cells per rank (rings padded with ``-1``).
    reference : list[torch.Tensor]
        Reference cells per rank.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    list[torch.Tensor]
        For each rank, the reference row of every owner-major row.
    """
    alignment = []
    for rank, (mine, theirs) in enumerate(zip(owned, reference, strict=True)):
        source = cell_keys(mine, num_nodes)
        target = cell_keys(theirs, num_nodes)
        assert source.numel() == target.numel(), (
            f"rank {rank}: {source.numel()} owned vs {target.numel()} reference"
        )
        order = torch.argsort(target)
        position = torch.searchsorted(target[order], source).clamp(
            max=max(target.numel() - 1, 0)
        )
        assert torch.equal(target[order][position], source), (
            f"rank {rank}: owned cells missing from the reference"
        )
        rows = order[position]
        assert rows.unique().numel() == rows.numel(), (
            f"rank {rank}: a reference cell is owned twice"
        )
        alignment.append(rows)
    return alignment
