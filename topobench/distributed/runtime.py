"""Halo-partitioned SCN on ``torch.distributed``: one process per worker.

Each process lifts its own core plus one-hop halo and keeps the cells it owns.
At setup it asks the owners of its ghost faces for them by vertex-tuple key
(one all-to-all per boundary matrix); owners answer in request order, so the
same index lists drive every later exchange:

* ``expand`` pulls ghost face values from their owners (all-to-all);
* ``fold`` pushes partial sums for ghost faces to their owners (all-to-all,
  then ``index_add`` at the owner).

Both use the autograd-aware collectives in ``torch.distributed.nn``, so the
backward of an expand is a fold and vice versa, and ``GraphNorm``'s
whole-graph statistics come from differentiable all-reduces. With parameter
gradients summed across processes, training computes the full-graph gradient.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn

from topobench.distributed.encoder_first import EncoderFirst
from topobench.distributed.halo import (
    WorkerShard,
    build_shard,
    cell_scale,
    encode_simplices,
    face_keys_needed,
    lift_shard_features,
    shard_faces,
)
from topobench.distributed.scn import (
    RANKS,
    hodge_operators,
    scn_forward,
)


@dataclass
class TrafficLog:
    """Bytes this process sends, per operation.

    Attributes
    ----------
    sent : dict[str, int]
        Bytes sent, keyed by operation.
    calls : dict[str, int]
        Number of calls, keyed by operation.
    """

    sent: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)

    def record(self, operation: str, num_bytes: int) -> None:
        """Add one exchange.

        Parameters
        ----------
        operation : str
            Operation name.
        num_bytes : int
            Bytes sent by this process.
        """
        self.sent[operation] = self.sent.get(operation, 0) + num_bytes
        self.calls[operation] = self.calls.get(operation, 0) + 1

    def reset(self) -> None:
        """Clear all records."""
        self.sent.clear()
        self.calls.clear()


def _compressed(
    rows: torch.Tensor,
    cols: torch.Tensor,
    values: torch.Tensor,
    num_rows: int,
    num_cols: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSR parts (row pointers, column indices, values) of a sparse matrix.

    Indices are 32-bit on the GPU when they fit (cuSPARSE takes both).
    Repeated entries stay separate; every product sums them, as coalescing
    would.

    Parameters
    ----------
    rows, cols : torch.Tensor
        Row and column of every stored entry.
    values : torch.Tensor
        Entry values.
    num_rows, num_cols : int
        Matrix shape.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Row pointers, column indices and values, ordered by row then column.
    """
    order = torch.argsort(rows * max(num_cols, 1) + cols)
    crow = torch.zeros(num_rows + 1, dtype=torch.long, device=rows.device)
    torch.cumsum(torch.bincount(rows, minlength=num_rows), 0, out=crow[1:])
    small = max(rows.numel(), num_rows, num_cols) < 2**31 - 1
    index = torch.int32 if small and rows.device.type == "cuda" else torch.long
    return crow.to(index), cols[order].to(index), values[order]


class _SparseProduct(torch.autograd.Function):
    """``A x`` whose backward ``A^T g`` uses the stored transpose.

    Autograd's own sparse products transpose and re-sort ``A`` in every
    backward pass; here both orientations are built once.
    """

    @staticmethod
    def forward(ctx, operator, transpose, x):
        ctx.operator, ctx.transpose = operator, transpose
        return operator.product(x, transpose)

    @staticmethod
    def backward(ctx, grad):
        return (
            None,
            None,
            ctx.operator.product(grad.contiguous(), not ctx.transpose),
        )


def _all_to_all_counts(counts: torch.Tensor) -> torch.Tensor:
    """Tell every process how many items this process will send it.

    Parameters
    ----------
    counts : torch.Tensor
        Items this process sends to each process.

    Returns
    -------
    torch.Tensor
        Items this process receives from each process.
    """
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts)
    return received


class TorchDistBoundaryOperator:
    r"""Boundary matrix ``B_k`` split across processes by coface ownership.

    Same interface as ``BoundaryOperator`` (``up``, ``down``, ``up_diagonal``)
    plus ``fold``, acting on this process's owned rows only.

    The local block is kept in CSR form in both orientations (``B`` for
    ``fold``, ``B^T`` for ``expand``), with 32-bit indices on the GPU and one
    shared value array when all values are equal, as for the unsigned
    incidences used here: 12 bytes per stored entry instead of 40 for a
    coalesced COO matrix and its transpose. The backward pass of each
    product uses the other orientation, so no product copies or re-sorts
    the matrix.

    ``up`` and ``down`` materialise a signal on the other space (``B B^T``
    goes through the cofaces, which for tetrahedra can be the largest
    tensor of a model). Both act on every channel separately, so a signal
    whose intermediate would exceed ``chunk_bytes`` is processed in groups
    of channels. The number of groups follows from the largest block over
    all processes, since every group is a separate exchange.

    Parameters
    ----------
    rows, cols : torch.Tensor
        Entries of the ``(n_owned_faces + n_ghosts, n_owned_cofaces)`` local
        block, on the compute device.
    values : torch.Tensor
        Entry values.
    shape : tuple[int, int]
        Shape of the local block.
    num_owned_faces : int
        Owned face rows at the top of ``matrix``.
    send_index : torch.Tensor
        Owned face rows other processes asked for, grouped by requester.
    send_counts : list[int]
        Rows each process asked this one for.
    recv_counts : list[int]
        Ghost rows this process holds per owner, in ghost-buffer order.
    traffic : TrafficLog
        Communication log.
    name : str
        Prefix for log records.

    Attributes
    ----------
    chunk_bytes : int
        Largest intermediate signal ``up`` and ``down`` materialise at once
        (class-wide; set it before building the operators).
    """

    chunk_bytes = 1 << 30

    def __init__(
        self,
        rows: torch.Tensor,
        cols: torch.Tensor,
        values: torch.Tensor,
        shape: tuple[int, int],
        num_owned_faces: int,
        send_index: torch.Tensor,
        send_counts: list[int],
        recv_counts: list[int],
        traffic: TrafficLog,
        name: str,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        uniform = values.numel() > 0 and bool((values == values[0]).all())
        self.csr = _compressed(rows, cols, values, *self.shape)
        self.csr_t = _compressed(cols, rows, values, *self.shape[::-1])
        if uniform:  # one value array serves both orientations
            self.csr_t = (*self.csr_t[:2], self.csr[2])
        self.num_owned_faces = num_owned_faces
        self.send_index = send_index
        self.send_counts = send_counts
        self.recv_counts = recv_counts
        self.traffic = traffic
        self.name = name
        self._diagonal = None
        largest = torch.tensor(self.shape, device=rows.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(largest, op=dist.ReduceOp.MAX)
        self.largest_shape = tuple(int(size) for size in largest)

    def _by_groups(self, x: torch.Tensor, rows: int, apply) -> torch.Tensor:
        """Apply a channel-wise operator to groups of ``x``'s channels.

        Each group's result is written into one output tensor, so only one
        group's intermediate exists at a time.

        Parameters
        ----------
        x : torch.Tensor
            Signal.
        rows : int
            Rows of the largest intermediate, over all processes.
        apply : callable
            The operator, acting on each column separately.

        Returns
        -------
        torch.Tensor
            ``apply(x)``.
        """
        width = x.size(1)
        groups = -(-rows * width * x.element_size() // self.chunk_bytes)
        groups = min(max(groups, 1), max(width, 1))
        if groups == 1:
            return apply(x)
        out, start = None, 0
        for group in x.tensor_split(groups, dim=1):
            value = apply(group.contiguous())
            if out is None:
                out = value.new_empty((value.size(0), width))
            out[:, start : start + group.size(1)] = value
            start += group.size(1)
        return out

    @property
    def num_cofaces(self) -> int:
        """Owned cofaces (columns of the local block)."""
        return self.shape[1]

    def product(
        self,
        x: torch.Tensor,
        transpose: bool = False,
        values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply by the local block or its transpose (no autograd).

        Parameters
        ----------
        x : torch.Tensor
            Dense signal on the matrix's column space.
        transpose : bool, optional
            Use ``B^T`` instead of ``B``.
        values : torch.Tensor, optional
            Values replacing ``B``'s, in its CSR order.

        Returns
        -------
        torch.Tensor
            Dense product.
        """
        crow, col, stored = self.csr_t if transpose else self.csr
        matrix = torch.sparse_csr_tensor(
            crow,
            col,
            stored if values is None else values,
            size=self.shape[::-1] if transpose else self.shape,
        )
        return matrix @ x

    def indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Row and column of every entry of the local block (int64).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Rows and columns, ordered by row.
        """
        crow, col, _ = self.csr
        rows = torch.repeat_interleave(
            torch.arange(self.shape[0], device=col.device),
            (crow[1:] - crow[:-1]).long(),
        )
        return rows, col.long()

    def _pull(self, x: torch.Tensor) -> torch.Tensor:
        outgoing = x[self.send_index]
        incoming = x.new_empty((sum(self.recv_counts), x.size(1)))
        self.traffic.record(
            f"{self.name}.expand", outgoing.numel() * outgoing.element_size()
        )
        return dist_fn.all_to_all_single(
            incoming, outgoing, self.recv_counts, self.send_counts
        )

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        r"""Compute :math:`B^\top x` for owned cofaces (pulls ghost faces).

        Parameters
        ----------
        x : torch.Tensor
            Owned face signal.

        Returns
        -------
        torch.Tensor
            Owned coface signal.
        """
        buffer = torch.cat([x, self._pull(x)])
        return _SparseProduct.apply(self, True, buffer)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """Owned face rows followed by the pulled ghost face rows.

        Parameters
        ----------
        x : torch.Tensor
            Owned face signal.

        Returns
        -------
        torch.Tensor
            Rows indexed like the local matrix's rows.
        """
        return torch.cat([x, self._pull(x)])

    def push(self, partial: torch.Tensor) -> torch.Tensor:
        """Add partial sums on ghost face rows into their owners' rows.

        Parameters
        ----------
        partial : torch.Tensor
            Values on the local row space (owned faces, then ghosts).

        Returns
        -------
        torch.Tensor
            Owned face rows, including the sums other processes pushed.
        """
        owned = partial[: self.num_owned_faces]
        outgoing = partial[self.num_owned_faces :].contiguous()
        incoming = partial.new_empty((sum(self.send_counts), partial.size(1)))
        self.traffic.record(
            f"{self.name}.fold", outgoing.numel() * outgoing.element_size()
        )
        received = dist_fn.all_to_all_single(
            incoming, outgoing, self.send_counts, self.recv_counts
        )
        return owned.index_add(0, self.send_index, received)

    def fold(self, y: torch.Tensor) -> torch.Tensor:
        r"""Compute :math:`B y` for owned faces (pushes ghost partial sums).

        Parameters
        ----------
        y : torch.Tensor
            Owned coface signal.

        Returns
        -------
        torch.Tensor
            Owned face signal.
        """
        return self.push(_SparseProduct.apply(self, False, y))

    def up(self, x: torch.Tensor) -> torch.Tensor:
        r"""Apply :math:`BB^\top` to an owned face signal.

        Parameters
        ----------
        x : torch.Tensor
            Owned face signal.

        Returns
        -------
        torch.Tensor
            Owned face signal.
        """
        return self._by_groups(
            x, max(self.largest_shape), lambda g: self.fold(self.expand(g))
        )

    def down(self, x: torch.Tensor) -> torch.Tensor:
        r"""Apply :math:`B^\top B` to an owned coface signal.

        Parameters
        ----------
        x : torch.Tensor
            Owned coface signal.

        Returns
        -------
        torch.Tensor
            Owned coface signal.
        """
        return self._by_groups(
            x, self.largest_shape[0], lambda g: self.expand(self.fold(g))
        )

    def up_diagonal(self) -> torch.Tensor:
        r"""Return the diagonal of :math:`BB^\top` on owned faces (cached).

        Returns
        -------
        torch.Tensor
            Owned face vector.
        """
        if self._diagonal is None:
            values = self.csr[2]
            ones = values.new_ones((self.shape[1], 1))
            with torch.no_grad():
                partial = self.product(ones, values=values.square())
                self._diagonal = self.push(partial).squeeze(1)
        return self._diagonal


@dataclass
class LocalPlan:
    """This process's piece of the partitioned complex.

    Attributes
    ----------
    shard : WorkerShard
        Lifted and owned cells.
    global_counts : list[int]
        Cells per rank across all processes.
    boundary : dict
        Distributed boundary matrices for ranks 1 and 2 (and 3 for
        tetrahedra), plus ``"adjacency"`` when the complex has an explicit
        binary edge up-adjacency (cycle basis).
    traffic : TrafficLog
        Communication log shared by the operators.
    timings : dict[str, float]
        Setup wall times in seconds.
    """

    shard: WorkerShard
    global_counts: list[int]
    boundary: dict
    traffic: TrafficLog
    timings: dict


def _exchange_operator(
    faces: torch.Tensor,
    columns: torch.Tensor,
    values: torch.Tensor,
    own_keys: torch.Tensor,
    num_cofaces: int,
    part: torch.Tensor,
    num_nodes: int,
    device: torch.device,
    traffic: TrafficLog,
    name: str,
) -> TorchDistBoundaryOperator:
    """Wire one distributed operator: resolve its faces locally or at owners.

    Parameters
    ----------
    faces : torch.Tensor
        Face of every entry, as a sorted vertex tuple.
    columns : torch.Tensor
        Local coface column of every entry.
    values : torch.Tensor
        Value of every entry, on ``device`` in the compute dtype.
    own_keys : torch.Tensor
        Sorted keys of this process's owned faces.
    num_cofaces : int
        Owned cofaces (columns of the local block).
    part : torch.Tensor
        Process id of every node; a face belongs to its first vertex's.
    num_nodes : int
        Number of nodes.
    device : torch.device
        Device for the local matrix and the exchanges.
    traffic : TrafficLog
        Communication log.
    name : str
        Prefix for log records.

    Returns
    -------
    TorchDistBoundaryOperator
        The local block and its exchange plan.

    Raises
    ------
    RuntimeError
        If a face is missing at its owner (insufficient halo).
    """
    me, world = dist.get_rank(), dist.get_world_size()
    owners = part[faces[:, 0]]
    face_keys = encode_simplices(faces, num_nodes)
    is_ghost = owners != me
    rows = torch.empty(faces.size(0), dtype=torch.long)
    position = torch.searchsorted(own_keys, face_keys[~is_ghost])
    if position.numel() and not torch.equal(
        own_keys[position.clamp(max=own_keys.numel() - 1)],
        face_keys[~is_ghost],
    ):
        raise RuntimeError("An owned face is missing locally.")
    rows[~is_ghost] = position

    # Unique ghost faces sorted by (owner, key): the ghost-buffer order.
    if bool(is_ghost.any()):
        requests, inverse = torch.unique(
            torch.stack([owners[is_ghost], face_keys[is_ghost]], dim=1),
            dim=0,
            return_inverse=True,
        )
    else:
        requests = torch.empty((0, 2), dtype=torch.long)
        inverse = torch.empty(0, dtype=torch.long)
    rows[is_ghost] = own_keys.numel() + inverse
    recv_counts = torch.bincount(requests[:, 0], minlength=world)
    send_counts = _all_to_all_counts(recv_counts.to(device)).cpu()
    asked = torch.empty(
        int(send_counts.sum()), dtype=torch.long, device=device
    )
    dist.all_to_all_single(
        asked,
        requests[:, 1].contiguous().to(device),
        send_counts.tolist(),
        recv_counts.tolist(),
    )
    asked = asked.cpu()
    send_index = torch.searchsorted(own_keys, asked)
    if asked.numel() and not torch.equal(
        own_keys[send_index.clamp(max=max(own_keys.numel() - 1, 0))], asked
    ):
        raise RuntimeError(
            "A requested face is missing at its owner; the halo does not "
            "cover every face of the owned cells."
        )
    return TorchDistBoundaryOperator(
        rows=rows.to(device),
        cols=columns.to(device),
        values=values,
        shape=(own_keys.numel() + requests.size(0), num_cofaces),
        num_owned_faces=own_keys.numel(),
        send_index=send_index.to(device),
        send_counts=send_counts.tolist(),
        recv_counts=recv_counts.tolist(),
        traffic=traffic,
        name=name,
    )


def build_local_plan(
    edges: torch.Tensor,
    part: torch.Tensor,
    num_nodes: int,
    device: torch.device,
    dtype: torch.dtype,
    complex_dim: int = 2,
    domain: str = "simplicial",
    max_length: int = 4,
    rank_order: torch.Tensor | None = None,
    cells: torch.Tensor | None = None,
) -> LocalPlan:
    """Lift this process's piece and wire up its exchanges.

    Parameters
    ----------
    edges : torch.Tensor
        Canonical global edges (``src < dst``).
    part : torch.Tensor
        Process id of every node.
    num_nodes : int
        Number of nodes.
    device : torch.device
        Device for local matrices and collectives.
    dtype : torch.dtype
        Dtype of the local matrices.
    complex_dim : int, optional
        Maximum simplex rank.
    domain : {"simplicial", "cell"}, optional
        Clique complex or ring complex (2-cells = chordless cycles).
    max_length : int, optional
        Longest ring (cell domain).
    rank_order : torch.Tensor, optional
        Global vertex order fixing ring owners (cell domain; defaults to
        decreasing degree, which every process computes identically).
    cells : torch.Tensor, optional
        Global 2-cells lifted beforehand (cell domain), e.g. TopoBench's
        cycle basis (``topobench.distributed.cycles``). The plan then has
        signed incidences and an ``"adjacency"`` operator, the binary edge
        up-adjacency CWN uses in place of ``B_2 B_2^T``.

    Returns
    -------
    LocalPlan
        Local cells and distributed boundary operators.

    Raises
    ------
    RuntimeError
        If an owner does not have a requested face (insufficient halo).
    """
    timings = {}
    start = time.perf_counter()
    shard = build_shard(
        dist.get_rank(),
        edges,
        part,
        complex_dim,
        domain,
        max_length,
        rank_order,
        cells=cells,
    )
    timings["lift_seconds"] = time.perf_counter() - start

    start = time.perf_counter()
    top = len(shard.owned) - 1
    keys = [
        encode_simplices(cells, num_nodes)
        if face_keys_needed(rank, top, domain)
        else None  # the top rank is never a face
        for rank, cells in enumerate(shard.owned)
    ]
    counts = torch.tensor(
        [cells.size(0) for cells in shard.owned], device=device
    )
    dist.all_reduce(counts)
    traffic = TrafficLog()
    boundary = {}
    signs = shard.signs or {}
    for rank in range(1, complex_dim + 1):
        faces, columns = shard_faces(shard, rank)
        values = signs.get(rank)
        if values is None:
            values = torch.ones(faces.size(0))
        boundary[rank] = _exchange_operator(
            faces,
            columns,
            values.to(device=device, dtype=dtype),
            keys[rank - 1],
            shard.owned[rank].size(0),
            part,
            num_nodes,
            device,
            traffic,
            f"B{rank}",
        )
    if shard.adjacency is not None:
        faces, columns = shard.adjacency
        boundary["adjacency"] = _exchange_operator(
            faces,
            columns,
            torch.ones(faces.size(0), device=device, dtype=dtype),
            keys[1],
            shard.owned[1].size(0),
            part,
            num_nodes,
            device,
            traffic,
            "A1",
        )
    timings["exchange_setup_seconds"] = time.perf_counter() - start
    return LocalPlan(
        shard=shard,
        global_counts=counts.cpu().tolist(),
        boundary=boundary,
        traffic=traffic,
        timings=timings,
    )


class DistributedModel:
    """SCN or CWN forward over this process's owned cells.

    Parameters
    ----------
    model : SCNNodeClassifier or CWNNodeClassifier
        Model replica (identical on every process).
    plan : LocalPlan
        This process's piece of the complex.
    x_0 : torch.Tensor
        Node features; only core and halo rows are read.
    num_nodes : int
        Number of nodes.
    device : torch.device
        Compute device.
    dtype : torch.dtype
        Compute dtype.
    encoder_first : bool, optional
        Evaluate the input encoders from node features (exact; the lifted
        input features are never built). GraphNorm's statistics become
        all-reduced sums computed once.
    architecture : {"scn", "cwn", "sccnn", "edhnn"}, optional
        Which backbone ``model`` carries. SCCNN uses ``B_3`` (tetrahedra)
        when the plan has rank 3; no model reads features above rank 2, and
        EDHNN reads node features only.
    keep_stages : bool, optional
        Return every stage output; otherwise only ``logits``, which lets
        each intermediate signal go as soon as the forward pass is done with
        it (most of them are kept for backward anyway when training).
    """

    def __init__(
        self,
        model,
        plan: LocalPlan,
        x_0: torch.Tensor,
        num_nodes: int,
        device: torch.device,
        dtype: torch.dtype,
        encoder_first: bool = False,
        architecture: str = "scn",
        keep_stages: bool = True,
    ) -> None:
        self.model = model
        self.keep_stages = keep_stages
        self.plan = plan
        self.architecture = architecture
        self.encoder = None
        domain = plan.shard.domain
        ranks = (0,) if architecture == "edhnn" else RANKS
        if encoder_first:
            cells = [plan.shard.owned[rank].to(device) for rank in ranks]
            self.features = None
            self.encoder = EncoderFirst(
                model,
                x_0.to(device),
                cells,
                dtype,
                reduce=_sum_across,
                scales=[cell_scale(rank, domain) for rank in ranks],
            )
            local_counts = [c.size(0) for c in cells]
        else:
            self.features = [
                f.to(device=device, dtype=dtype)
                for f in lift_shard_features(
                    plan.shard, x_0, num_nodes, ranks=ranks
                )
            ]
            local_counts = [f.size(0) for f in self.features]
        self.operators = (
            hodge_operators(plan.boundary, local_counts, dtype, device)
            if architecture == "scn"
            else None
        )
        self.global_counts = plan.global_counts

    def _graph_norm(self, norm, x: torch.Tensor, rank: int) -> torch.Tensor:
        count = self.global_counts[rank]
        total = dist_fn.all_reduce(x.sum(dim=0))
        self.plan.traffic.record(
            "graphnorm.allreduce", 2 * x.size(1) * x.element_size()
        )
        centred = x - total / count * norm.mean_scale
        variance = dist_fn.all_reduce((centred * centred).sum(dim=0)) / count
        return norm.weight * centred / (variance + norm.eps).sqrt() + norm.bias

    def __call__(self) -> dict:
        """Run the forward pass.

        Returns
        -------
        dict
            Stage outputs for owned rows; ``logits`` are for core nodes.
        """
        encode = None if self.encoder is None else self.encoder.encode
        if self.architecture == "edhnn":
            from topobench.distributed.edhnn import edhnn_forward

            return edhnn_forward(
                self.model,
                self.features,
                self.plan.boundary[1],
                self._graph_norm,
                encode=encode,
                keep_stages=self.keep_stages,
            )
        if self.architecture == "sccnn":
            from topobench.distributed.sccnn import sccnn_forward

            return sccnn_forward(
                self.model,
                self.features,
                self.plan.boundary,
                self._graph_norm,
                encode=encode,
                keep_stages=self.keep_stages,
            )
        if self.architecture == "cwn":
            from topobench.distributed.cwn import cwn_forward

            return cwn_forward(
                self.model,
                self.features,
                self.plan.boundary,
                self._graph_norm,
                encode=encode,
                keep_stages=self.keep_stages,
            )
        return scn_forward(
            self.model,
            self.features,
            self.plan.boundary,
            self.operators,
            self._graph_norm,
            encode=encode,
            keep_stages=self.keep_stages,
        )


class DistributedSCN(DistributedModel):
    """SCN forward over this process's owned cells (see ``DistributedModel``)."""


def _sum_across(value: torch.Tensor) -> torch.Tensor:
    """Sum a tensor over processes without autograd (data statistics).

    Parameters
    ----------
    value : torch.Tensor
        Local tensor.

    Returns
    -------
    torch.Tensor
        Sum over all processes.
    """
    value = value.detach().clone()
    dist.all_reduce(value)
    return value


def all_reduce_gradients(model: torch.nn.Module) -> None:
    """Sum parameter gradients across processes.

    Parameters
    ----------
    model : torch.nn.Module
        Model replica.
    """
    for parameter in model.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad)


def gather_rows(values: torch.Tensor) -> torch.Tensor:
    """Concatenate a variable-length tensor from every process.

    Parameters
    ----------
    values : torch.Tensor
        Local rows.

    Returns
    -------
    torch.Tensor
        Rows of all processes in process order.
    """
    world = dist.get_world_size()
    size = torch.tensor([values.size(0)], device=values.device)
    sizes = [torch.zeros_like(size) for _ in range(world)]
    dist.all_gather(sizes, size)
    sizes = [int(s) for s in sizes]
    padded = values.new_zeros((max(sizes), *values.shape[1:]))
    padded[: values.size(0)] = values
    chunks = [torch.zeros_like(padded) for _ in range(world)]
    dist.all_gather(chunks, padded)
    return torch.cat(
        [chunk[:n] for chunk, n in zip(chunks, sizes, strict=True)]
    )


__all__ = [
    "RANKS",
    "DistributedModel",
    "DistributedSCN",
    "LocalPlan",
    "TorchDistBoundaryOperator",
    "TrafficLog",
    "all_reduce_gradients",
    "build_local_plan",
    "gather_rows",
]
