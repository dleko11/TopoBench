"""EDHNN (TopoBench ``edgnn``) on the one-hop neighbourhood hypergraph.

The hypergraph has one hyperedge per node, its closed neighbourhood
(``khop_large_scale`` with ``k = 1``). EDHNN's ``EquivSetConv`` is

    X_e  = sum_{v in e} W1(X_v)
    X_v' = sum_{e ni v} W2([X_v, X_e])
    X    = W((1 - alpha) X' + alpha X0)

so its messages are per membership ``(v, e)`` and nonlinear, not a product
with the incidence matrix. Each hyperedge is owned with its centre, whose
one-hop halo holds all members. The owner pulls its ghost members' states,
computes ``X_e`` and the membership messages, and pushes the partial node
sums back to the members' owners; everything else acts row by row. Only
node features are encoded (EDHNN never reads hyperedge features).
"""

from __future__ import annotations

import torch
import torch_scatter
from torch_geometric.data import Data

from topobench.distributed.scn import Stages, relu_dropout
from topobench.nn.backbones.hypergraph.edgnn import EDGNN, customMLP
from topobench.nn.encoders.all_cell_encoder import AllCellFeatureEncoder
from topobench.nn.readouts.propagate_signal_down import PropagateSignalDown
from topobench.nn.wrappers.hypergraph.hypergraph_wrapper import (
    HypergraphWrapper,
)
from topobench.transforms.liftings.graph2hypergraph.khop_lifting_large_scale import (
    HypergraphKHopLiftingLargeScale,
)


class EDHNNNodeClassifier(torch.nn.Module):
    """EDHNN with the submodules of ``TBModel`` (configs/model/hypergraph/edgnn.yaml).

    Parameters
    ----------
    in_channels : int
        Node feature dimension.
    hidden_channels : int
        Hidden dimension.
    num_classes : int
        Number of classes (labels for multilabel tasks).
    n_layers : int, optional
        ``All_num_layers`` (config default 1).
    dropout : float, optional
        Backbone dropout (config default 0.5).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        n_layers: int = 1,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.feature_encoder = AllCellFeatureEncoder(
            in_channels=[in_channels],
            out_channels=hidden_channels,
            proj_dropout=0.0,
            selected_dimensions=[0],
        )
        self.backbone = HypergraphWrapper(
            EDGNN(
                num_features=hidden_channels,
                input_dropout=0.0,
                dropout=dropout,
                activation="relu",
                MLP_num_layers=1,
                All_num_layers=n_layers,
                edconv_type="EquivSet",
                aggregate="add",
            ),
            out_channels=hidden_channels,
            num_cell_dimensions=1,
        )
        self.readout = PropagateSignalDown(
            readout_name="PropagateSignalDown",
            num_cell_dimensions=1,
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
            Lifted batch.

        Returns
        -------
        dict
            Model output with ``logits``.
        """
        model_out = self.feature_encoder(batch)
        model_out = self.backbone(model_out)
        return self.readout(model_out=model_out, batch=batch)


def build_hypergraph_reference_batch(
    x_0: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    feature_lifting: str | None = None,
) -> Data:
    """Lift the whole graph with ``HypergraphKHopLiftingLargeScale`` (k=1).

    Parameters
    ----------
    x_0 : torch.Tensor
        Node features.
    edge_index : torch.Tensor
        Undirected edge index.
    y : torch.Tensor
        Node labels.
    feature_lifting : str or None, optional
        ``None`` (default; EDHNN never reads hyperedge features) or
        ``"ProjectionSum"``.

    Returns
    -------
    Data
        Lifted batch with ``batch_0``.
    """
    lifting = HypergraphKHopLiftingLargeScale(
        k_value=1, feature_lifting=feature_lifting
    )
    batch = lifting(Data(x=x_0, edge_index=edge_index, y=y))
    if "x_0" not in batch:
        batch["x_0"] = x_0
    batch["batch_0"] = torch.zeros(x_0.size(0), dtype=torch.long)
    return batch


def cast_hypergraph_batch(batch: Data, dtype: torch.dtype) -> Data:
    """Cast node features and the incidence.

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
    batch["x_0"] = batch["x_0"].to(dtype)
    batch["incidence_hyperedges"] = batch["incidence_hyperedges"].to(dtype)
    return batch


def _check_supported(network: EDGNN) -> None:
    conv = network.conv
    if network.edconv_type != "EquivSet" or conv.aggr not in ("add", "sum"):
        raise NotImplementedError("Only EquivSet convolutions with sum.")
    for mlp in (conv.W1, conv.W2, conv.W):
        if isinstance(mlp, customMLP):
            norms = [type(m) for m in mlp.normalizations]
            if any(n is not torch.nn.Identity for n in norms):
                raise NotImplementedError("Normalised MLPs are not local.")


def edhnn_forward(
    model, features, exchange, graph_norm, encode=None, keep_stages=True
) -> dict:
    """Run EDHNN's encoder, layers, wrapper and readout on partitioned rows.

    Parameters
    ----------
    model : EDHNNNodeClassifier
        Model whose trained modules are reused.
    features : list[torch.Tensor] or None
        ``[x_0]`` (unused when ``encode`` is given).
    exchange : object
        Node-hyperedge incidence operator with ``gather`` (owned plus ghost
        member rows), ``push`` (partial node sums to owners), and the
        ``indices()`` and ``num_cofaces`` of a local matrix whose rows are
        those member rows and whose columns are the owned hyperedges.
    graph_norm : callable or None
        ``graph_norm(norm_module, x, rank)`` with whole-graph statistics.
    encode : callable, optional
        ``encode(rank)`` returning the encoder output.
    keep_stages : bool, optional
        Return every stage; otherwise only ``logits``.

    Returns
    -------
    dict
        Stage name to tensor.
    """
    network = model.backbone.backbone
    _check_supported(network)
    conv = network.conv
    rows, cols = exchange.indices()
    num_edges = exchange.num_cofaces
    if encode is not None:
        x0 = encode(0)
    else:
        encoder = model.feature_encoder.encoder_0
        x0 = graph_norm(encoder.BN, features[0], 0)
        x0 = relu_dropout(encoder.linear(x0), encoder.dropout)
    stages = Stages(keep_stages)
    stages["encoder/x_0"] = x0
    x = x0
    for index in range(network.nlayer):
        x = network.dropout(x)
        buffer = exchange.gather(x)
        members = conv.W1(buffer)[rows]
        x_e = torch_scatter.scatter(
            members, cols, dim=0, dim_size=num_edges, reduce="sum"
        )
        messages = conv.W2(torch.cat([buffer[rows], x_e[cols]], dim=-1))
        partial = torch_scatter.scatter(
            messages, rows, dim=0, dim_size=buffer.size(0), reduce="sum"
        )
        x = exchange.push(partial)
        x = conv.W((1 - conv.alpha) * x + conv.alpha * x0)
        x = network.act(x)
        stages[f"layer{index}/x_0"] = x
    x = network.dropout(x)
    wrapper = model.backbone
    if wrapper.residual_connections:
        x = wrapper.ln_0(x + x0)
    stages["backbone/x_0"] = x
    stages["readout/x_0"] = x
    stages["logits"] = model.readout.linear(x)
    return stages


def edhnn_reference_logits(model: EDHNNNodeClassifier, batch: Data):
    """Logits of the real TopoBench forward on the full lifted graph.

    Parameters
    ----------
    model : EDHNNNodeClassifier
        Model.
    batch : Data
        Lifted full-graph batch (left unchanged).

    Returns
    -------
    torch.Tensor
        Node logits.
    """
    return model(batch.clone())["logits"]


__all__ = [
    "EDHNNNodeClassifier",
    "build_hypergraph_reference_batch",
    "cast_hypergraph_batch",
    "edhnn_forward",
    "edhnn_reference_logits",
]
