"""SCCNN node classifier (``sccnn_custom``): reference and partitioned forward.

TopoBench's ``SCCNNCustom`` mixes ranks 0-2 with Chebyshev filters of the
Hodge Laplacians ``B_1 B_1^T``, ``B_1^T B_1``, ``B_2 B_2^T``, ``B_2^T B_2``
and, when the complex has tetrahedra, ``B_3 B_3^T`` (otherwise zero), plus
the incidence projections ``B_1 x_1``, ``B_1^T x_0``, ``B_2 x_2`` and
``B_2^T x_1``. All are products with the unsigned incidences, so the
distributed forward replaces them by the boundary operators' ``up``,
``down``, ``fold`` and ``expand``. The layer is reproduced term by term,
including two quirks of the TopoBench implementation that are kept for
comparability: the edge "up" filter applies ``B_1^T B_1`` (as the "down"
one does), and in the edge-to-triangle term the ``B_2^T B_2`` filter is
overwritten by the ``B_3 B_3^T`` one.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from topobench.distributed.halo import HaloPlan
from topobench.distributed.operators import (
    CommLog,
    DistributedBoundaryOperator,
    distributed_graph_norm,
)
from topobench.distributed.scn import (
    RANKS,
    batch_vectors,
    encode_inputs,
    wrap_and_read_out,
)
from topobench.nn.backbones.simplicial.incidence_operators import (
    zero_operator,
)
from topobench.nn.backbones.simplicial.sccnn import SCCNNCustom
from topobench.nn.encoders.all_cell_encoder import AllCellFeatureEncoder
from topobench.nn.readouts.propagate_signal_down import PropagateSignalDown
from topobench.nn.wrappers.simplicial.sccnn_wrapper import SCCNNWrapper
from topobench.transforms.liftings.graph2simplicial.clique_lifting import (
    SimplicialCliqueLiftingSelective,
)


class SCCNNNodeClassifier(torch.nn.Module):
    """SCCNN with the submodules of ``TBModel`` (configs/model/simplicial/sccnn_custom.yaml).

    Parameters
    ----------
    in_channels : int
        Input feature dimension, shared by ranks 0-2 under ``ProjectionSum``.
    hidden_channels : int
        Hidden dimension.
    num_classes : int
        Number of classes (labels for multilabel tasks).
    n_layers : int, optional
        Number of SCCNN layers (config default 1).
    conv_order : int, optional
        Chebyshev order (config default 1).
    sc_order : int, optional
        Simplicial-complex order (config default 3).
    update_func : str, optional
        Layer nonlinearity (config default ``"sigmoid"``).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        n_layers: int = 1,
        conv_order: int = 1,
        sc_order: int = 3,
        update_func: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.feature_encoder = AllCellFeatureEncoder(
            in_channels=[in_channels] * len(RANKS),
            out_channels=hidden_channels,
            proj_dropout=0.0,
            selected_dimensions=list(RANKS),
        )
        width = [hidden_channels] * len(RANKS)
        self.backbone = SCCNNWrapper(
            SCCNNCustom(
                in_channels_all=width,
                hidden_channels_all=width,
                conv_order=conv_order,
                sc_order=sc_order,
                aggr_norm=False,
                update_func=update_func,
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


def build_clique_reference_batch(
    x_0: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    complex_dim: int = 3,
    feature_lifting: str | None = "ProjectionSum",
) -> Data:
    """Lift the whole graph with TopoBench's ``clique_selective`` transform.

    Parameters
    ----------
    x_0 : torch.Tensor
        Node features.
    edge_index : torch.Tensor
        Undirected edge index.
    y : torch.Tensor
        Node labels.
    complex_dim : int, optional
        Top simplex rank (3 adds tetrahedra, which SCCNN reads via ``B_3``).
    feature_lifting : str or None, optional
        ``"ProjectionSum"``, or ``None`` for node features only.

    Returns
    -------
    Data
        Lifted full-graph batch with ``batch_i`` vectors for ranks 0-2.
    """
    lifting = SimplicialCliqueLiftingSelective(
        complex_dim=complex_dim,
        signed=False,
        feature_lifting=feature_lifting,
        neighborhoods=[f"incidence-{r}" for r in range(1, complex_dim + 1)],
    )
    batch = lifting(Data(x=x_0, edge_index=edge_index, y=y))
    if "x_0" not in batch:
        batch["x_0"] = x_0
    return batch_vectors(batch)


def cast_clique_batch(batch: Data, dtype: torch.dtype) -> Data:
    """Cast features and every incidence of a lifted batch.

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
    rank = 1
    while f"incidence_{rank}" in batch:
        batch[f"incidence_{rank}"] = batch[f"incidence_{rank}"].to(dtype)
        rank += 1
    return batch


def clique_reference_cells(batch: Data) -> list[torch.Tensor]:
    """Sorted vertex tuples of every rank, in reference row order.

    Parameters
    ----------
    batch : Data
        Lifted full-graph batch.

    Returns
    -------
    list[torch.Tensor]
        Per rank, ``(n, rank + 1)`` sorted vertex tuples.
    """
    cells = [torch.arange(batch.x_0.size(0)).view(-1, 1)]
    rank = 1
    while f"incidence_{rank}" in batch:
        incidence = batch[f"incidence_{rank}"].coalesce()
        rows, cols = incidence.indices()
        num_cells = incidence.size(1)
        order = torch.argsort(cols * incidence.size(0) + rows)
        faces = rows[order].view(num_cells, rank + 1)
        vertices = cells[rank - 1][faces].view(num_cells, -1)
        # Each vertex lies in ``rank`` of the ``rank + 1`` faces.
        cells.append(vertices.sort(dim=1).values[:, ::rank])
        rank += 1
    return cells


def _total(*terms):
    """Sum of the given tensors, skipping ``None``."""
    total = None
    for term in terms:
        if term is not None:
            total = term if total is None else total + term
    return total


def _power_series(operator, order, term):
    r"""Compute :math:`\sum_{p=1}^{P} A^p t_p` by Horner's scheme.

    ``A (t_1 + A (t_2 + \dots + A t_P))`` applies ``A`` ``P`` times, however
    many signals the ``t_p`` collect.

    Parameters
    ----------
    operator : callable
        The operator ``A``; ``zero_operator`` makes the sum vanish.
    order : int
        Highest power ``P``.
    term : callable
        ``term(p)`` returning ``t_p``, evaluated from ``p = P`` down.

    Returns
    -------
    torch.Tensor or None
        The sum, or ``None`` for the zero operator.
    """
    if operator is zero_operator:
        return None
    total = None
    for power in range(order, 0, -1):
        total = _total(term(power), total)
        total = operator(total)
    return total


def _layer_forward(layer, x_all, laplacians, boundary):
    r"""``SCCNNLayer.forward`` with every incidence product exchanged.

    TopoBench stacks the filtered signals of each rank (``x_1_all`` holds
    ``B_1^T x_0``, ``L_{down,1} B_1^T x_0``, ..., ``x_1``, ...) and mixes
    the stack with one weight slice per slot,
    ``einsum("nik,iok->no", stack, weight)``. Every slot is a linear
    operator ``A`` (a product of incidences and Laplacians) applied to one of
    the layer inputs ``z``, so its contribution ``A(z) W_k`` equals
    ``A(z W_k)``. Here the weights are applied first: the filtered signals
    are never stacked or kept, the slots behind the same Laplacian power
    share its applications (Horner's scheme, which also merges TopoBench's
    duplicated slots), and autograd keeps only the inputs for the weight
    gradients, since the sparse products keep nothing. This uses fewer
    sparse products than the stacked form, and the result is the same up
    to rounding.

    Slot order (``P`` is ``conv_order``, ``p = 1..P``), as in TopoBench:

    * ``weight_0``: ``x_0``, ``L_0^p x_0``, ``B_1 x_1``, ``L_0^p B_1 x_1``;
    * ``weight_1``: ``B_1^T x_0``, ``L_{down,1}^p B_1^T x_0``,
      ``L_{up,1}^p B_1^T x_0``; ``x_1``, ``L_{down,1}^p x_1`` twice (the
      "up" filter applies ``L_{down,1}`` too); ``B_2 x_2``,
      ``L_{down,1}^p B_2 x_2``, ``L_{up,1}^p B_2 x_2``;
    * ``weight_2``: ``B_2^T x_1``, ``L_{up,2}^p B_2^T x_1`` twice (the
      ``L_{down,2}`` term is overwritten); ``x_2``, ``L_{down,2}^p x_2``,
      ``L_{up,2}^p x_2``.

    Parameters
    ----------
    layer : SCCNNLayer
        Trained layer whose weights are reused (``aggr_norm`` off, so its
        Chebyshev filter is plain operator powers).
    x_all : tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Node, edge and triangle states (owned rows).
    laplacians : tuple
        ``L_0, L_down_1, L_up_1, L_down_2, L_up_2`` as callables.
    boundary : dict
        Boundary operators for ranks 1 and 2 (``fold`` = ``B x``,
        ``expand`` = ``B^T x``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Updated states.
    """
    x_0, x_1, x_2 = x_all
    l_0, l_down_1, l_up_1, l_down_2, l_up_2 = laplacians
    order = layer.conv_order
    fold_1, expand_1 = boundary[1].fold, boundary[1].expand
    fold_2, expand_2 = boundary[2].fold, boundary[2].expand

    def mix(x, weight, *slots):
        """``x`` times the sum of the weight's slices for ``slots``."""
        matrix = weight[:, :, slots[0]]
        for slot in slots[1:]:
            matrix = matrix + weight[:, :, slot]
        return x @ matrix

    w = layer.weight_0
    y_0 = _total(
        mix(x_0, w, 0),
        fold_1(mix(x_1, w, order + 1)),
        _power_series(
            l_0,
            order,
            lambda p: mix(x_0, w, p) + fold_1(mix(x_1, w, order + 1 + p)),
        ),
    )

    w = layer.weight_1
    own, top = 1 + 2 * order, 2 + 4 * order  # first x_1 and x_2 slots
    y_1 = _total(
        expand_1(mix(x_0, w, 0)),
        mix(x_1, w, own),
        fold_2(mix(x_2, w, top)),
        _power_series(
            l_down_1,
            order,
            lambda p: _total(
                expand_1(mix(x_0, w, p)),
                mix(x_1, w, own + p, own + order + p),
                fold_2(mix(x_2, w, top + p)),
            ),
        ),
        _power_series(
            l_up_1,
            order,
            lambda p: expand_1(mix(x_0, w, order + p))
            + fold_2(mix(x_2, w, top + order + p)),
        ),
    )

    w = layer.weight_2
    own = 1 + 2 * order  # first x_2 slot
    y_2 = _total(
        expand_2(mix(x_1, w, 0)),
        mix(x_2, w, own),
        _power_series(l_down_2, order, lambda p: mix(x_2, w, own + p)),
        _power_series(
            l_up_2,
            order,
            lambda p: expand_2(mix(x_1, w, p, order + p))
            + mix(x_2, w, own + order + p),
        ),
    )
    if layer.update_func is None:
        return y_0, y_1, y_2
    return layer.update(y_0), layer.update(y_1), layer.update(y_2)


def sccnn_forward(model, features, boundary, graph_norm, encode=None) -> dict:
    """Run SCCNN's encoder, layers, wrapper and readout on partitioned signals.

    Parameters
    ----------
    model : SCCNNNodeClassifier
        Model whose trained modules are reused.
    features : list[torch.Tensor] or None
        Input features of ranks 0-2 (unused when ``encode`` is given).
    boundary : dict
        Boundary operators for ranks 1, 2 and, with tetrahedra, 3.
    graph_norm : callable or None
        ``graph_norm(norm_module, x, rank)`` with whole-graph statistics.
    encode : callable, optional
        ``encode(rank)`` returning the encoder output for that rank.

    Returns
    -------
    dict
        Stage name to tensor.
    """
    network = model.backbone.backbone
    if network.layers and network.layers[0].aggr_norm:
        raise NotImplementedError("aggr_norm is not supported.")
    encoded = encode_inputs(model, features, graph_norm, encode)
    stages = {f"encoder/x_{rank}": encoded[rank] for rank in RANKS}
    x = (
        network.in_linear_0(encoded[0]),
        network.in_linear_1(encoded[1]),
        network.in_linear_2(encoded[2]),
    )
    laplacians = (
        boundary[1].up,
        boundary[1].down,
        boundary[2].up,
        boundary[2].down,
        boundary[3].up if 3 in boundary else zero_operator,
    )
    for index, layer in enumerate(network.layers):
        x = _layer_forward(layer, x, laplacians, boundary)
        for rank in RANKS:
            stages[f"layer{index}/x_{rank}"] = x[rank]
    return wrap_and_read_out(model, list(x), encoded, boundary, stages)


def sccnn_reference_stages(model: SCCNNNodeClassifier, batch: Data) -> dict:
    """Run the real TopoBench forward on the full lifted graph.

    Parameters
    ----------
    model : SCCNNNodeClassifier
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
                for rank in RANKS:
                    stages[f"layer{index}/x_{rank}"] = output[rank]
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


def sccnn_distributed_stages(
    model: SCCNNNodeClassifier,
    plan: HaloPlan,
    features: list[torch.Tensor],
    comm: CommLog,
    grad: bool = False,
) -> dict:
    """Run SCCNN across simulated workers, exchanging only ghost values.

    Parameters
    ----------
    model : SCCNNNodeClassifier
        Model.
    plan : HaloPlan
        Owner-partitioned clique complex (dimension 2 or 3).
    features : list[torch.Tensor]
        Owner-major input features of ranks 0-2.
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
        for rank in range(1, plan.complex_dim + 1)
    }
    comm.phase = "forward"

    def graph_norm(norm, x, rank):
        return distributed_graph_norm(
            norm, x, plan.offsets[rank], comm, f"encoder{rank}.graphnorm"
        )

    with torch.set_grad_enabled(grad):
        return sccnn_forward(model, features, boundary, graph_norm)
