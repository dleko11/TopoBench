"""Train SCN, SCCNN or CWN full-graph or halo-distributed (exact).

``--model`` selects the domain: SCN on the clique 2-complex, SCCNN
(``sccnn_custom``) on the clique complex up to ``--complex-dim`` (3 adds
tetrahedra), CWN on the ring complex (chordless cycles up to
``--ring-length``) or, with ``--cwn-cells cycles``, on TopoBench's cycle
basis (``CellCycleLiftingSelective``, cycles up to ``--max-cycle-length``).
The cycle basis is global, so rank 0 lifts the whole graph once (cached
under ``<data-dir>/cycle_basis``) and every process keeps its own cycles.

Both modes share the model, initial weights, split, optimizer, schedule and
early stopping; they differ only in how the forward pass is computed.

Full graph (one GPU, TopoBench clique lifting and real modules):
    python scripts/distributed/train_scn.py --mode full --dataset cora_full

Halo-distributed (one process per GPU):
    torchrun --nproc_per_node 4 scripts/distributed/train_scn.py \
        --mode dist --dataset cora_full

Equivalence check (float64, dropout off; rank 0 also runs the full graph and
compares logits, gradients and the loss of every training step):
    torchrun --nproc_per_node 4 scripts/distributed/train_scn.py \
        --mode check --dataset cora_full
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch_geometric.datasets import (
    Coauthor,
    CoraFull,
    HeterophilousGraphDataset,
    Yelp,
)

from topobench.data.utils.split_utils import random_splitting
from topobench.distributed import managed
from topobench.distributed.cwn import (
    CWNNodeClassifier,
    build_cycle_reference_batch,
    build_ring_reference_batch,
    cast_ring_batch,
)
from topobench.distributed.cycles import anchor_counts, cycle_basis_cells
from topobench.distributed.edhnn import (
    EDHNNNodeClassifier,
    build_hypergraph_reference_batch,
    cast_hypergraph_batch,
)
from topobench.distributed.encoder_first import EncoderFirstSCN
from topobench.distributed.halo import (
    build_halo_plan,
    canonical_edges,
    partition_nodes,
    vertex_weights,
)
from topobench.distributed.metrics import (
    COUNTABLE,
    metric_counts,
    metric_from_counts,
    metric_value,
)
from topobench.distributed.offload import OffloadActivations
from topobench.distributed.residency import Residency
from topobench.distributed.rings import owned_counts
from topobench.distributed.runtime import (
    DistributedModel,
    TorchDistBoundaryOperator,
    all_reduce_gradients,
    build_local_plan,
    gather_rows,
)
from topobench.distributed.sccnn import (
    SCCNNNodeClassifier,
    build_clique_reference_batch,
    cast_clique_batch,
)
from topobench.distributed.scn import (
    SCNNodeClassifier,
    build_reference_batch,
    cast_batch,
)
from topobench.distributed.stream import StreamedSCN

# Domain and depth of each model (TopoBench config defaults).
MODELS = {
    "scn": dict(domain="simplicial", complex_dim=2, n_layers=1),
    "sccnn": dict(domain="simplicial", complex_dim=3, n_layers=1),
    "cwn": dict(domain="cell", complex_dim=2, n_layers=4),
    "edhnn": dict(domain="hypergraph", complex_dim=1, n_layers=1),
}

# Full-graph SCN hyperparameters selected in the paper (Table: optuna_hparams).
DATASETS = {
    "cora_full": dict(
        train_prop=0.7, metric="accuracy", lr=1e-3, wd=1e-3, hidden=128
    ),
    "amazon_ratings": dict(
        train_prop=0.5, metric="accuracy", lr=1e-2, wd=0.0, hidden=64
    ),
    "questions": dict(
        train_prop=0.5, metric="auroc", lr=1e-2, wd=1e-4, hidden=128
    ),
    # Cluster-TNN's tolokers runs use TopoBench's untuned defaults for every
    # model (tolokers_full / tolokers_partitioning), all on split fold 0.
    "tolokers": dict(
        train_prop=0.5, metric="auroc", lr=1e-3, wd=0.0, hidden=128
    ),
    # No full-graph hyperparameters exist for Physics (full graph did not fit);
    # these are the Cluster-TNN-selected SCN values and its 70% split.
    "coauthor_physics": dict(
        train_prop=0.7, metric="accuracy", lr=1e-2, wd=0.0, hidden=32
    ),
    # Inductive GraphSAINT split; SCN values from the Cluster-TNN Optuna
    # search (optuna_inductive_partitioning_yelp_split_fixed_inductive).
    "yelp": dict(
        split="fixed",
        inductive=True,
        multilabel=True,
        metric="f1_micro",
        lr=1e-3,
        wd=0.0,
        hidden=128,
    ),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--mode",
        choices=["full", "dist", "check", "stream", "first"],
        required=True,
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--data-dir", default="datasets")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=sorted(MODELS), default="scn")
    parser.add_argument(
        "--complex-dim",
        type=int,
        default=None,
        help="Clique complex dimension (SCCNN default 3, SCN fixed at 2).",
    )
    parser.add_argument(
        "--ring-length", type=int, default=4, help="Longest ring (CWN)."
    )
    parser.add_argument(
        "--cwn-cells",
        choices=["rings", "cycles"],
        default="rings",
        help="CWN 2-cells: chordless rings, lifted by each process from its "
        "halo, or TopoBench's cycle basis (CellCycleLiftingSelective, as in "
        "Cluster-TNN), lifted once on rank 0 and partitioned.",
    )
    parser.add_argument(
        "--max-cycle-length",
        type=int,
        default=9,
        help="Longest basis cycle kept (--cwn-cells cycles; TopoBench's "
        "cycle_selective uses 9).",
    )
    parser.add_argument(
        "--drop-crossing",
        type=int,
        default=0,
        help="Ablation: split the graph into this many METIS parts (PyG "
        "ClusterData, Cluster-TNN's partitioner) and remove every edge "
        "between parts, and with it every cell that spans parts; training "
        "stays full batch. 0 keeps the whole graph.",
    )
    parser.add_argument(
        "--n-layers", type=int, default=None, help="Default: the model's."
    )
    parser.add_argument("--proj-dropout", type=float, default=0.3)
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Backbone dropout (EDHNN only; TopoBench default 0.5).",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument(
        "--lr", type=float, default=None, help="Override the dataset's lr."
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Override the dataset's weight decay.",
    )
    parser.add_argument(
        "--hidden", type=int, default=None, help="Override the hidden size."
    )
    parser.add_argument(
        "--lr-step",
        type=int,
        default=50,
        help="StepLR step size in epochs (TopoBench's 50); 0 = constant lr.",
    )
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Log to this wandb project (rank 0 only); unset = no wandb.",
    )
    parser.add_argument("--wandb-entity", default="topobench-scalability")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument(
        "--offload-activations",
        action="store_true",
        help="Keep large activations saved for backward in pinned host "
        "memory during training steps (exact; costs host transfers).",
    )
    parser.add_argument(
        "--operator-chunk-mb",
        type=float,
        default=1024,
        help="Largest intermediate signal a Laplacian product (up/down) "
        "materialises; wider signals go in groups of channels.",
    )
    parser.add_argument(
        "--managed-memory",
        action="store_true",
        help="Allocate every GPU tensor in CUDA managed memory, so a "
        "process may hold more than its GPU (pages migrate on demand).",
    )
    parser.add_argument(
        "--park-idle-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Inductive runs: keep the structure of the graph not in use "
        "(evaluation graph while training, and vice versa) in host memory.",
    )
    parser.add_argument(
        "--memory-snapshot",
        default=None,
        help="Directory for CUDA allocator snapshots, one per process, "
        "dumped on out-of-memory and at the end (open in "
        "pytorch.org/memory_viz or summarise with memory_breakdown.py).",
    )
    parser.add_argument(
        "--train-diagnostics",
        action="store_true",
        help="At every check also score the training nodes (in the full "
        "graph and, for inductive data, the training graph). Costly on "
        "large graphs, so off by default; timed runs should leave it off.",
    )
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--node-weight", choices=["none", "cells"], default="cells"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float64"], default="float32"
    )
    parser.add_argument(
        "--feature-dim", type=int, default=0, help="0 keeps all features."
    )
    parser.add_argument("--check-steps", type=int, default=20)
    parser.add_argument(
        "--check-sync",
        action="store_true",
        help="In --mode check, reset the distributed model to the full-graph "
        "model's parameters after every step, so per-step gaps measure the "
        "computation rather than diverging optimizer trajectories.",
    )
    parser.add_argument(
        "--encoder-first",
        action="store_true",
        help="Encode inputs from node features in --mode dist/check.",
    )
    parser.add_argument(
        "--parts",
        type=int,
        default=6,
        help="Parts on one GPU in --mode stream or first (1 = whole graph).",
    )
    parser.add_argument("--out", default="logs/distributed/train")
    args = parser.parse_args()
    if args.managed_memory and (
        args.offload_activations or args.memory_snapshot
    ):
        parser.error(
            "--managed-memory replaces PyTorch's allocator; it cannot be "
            "combined with --offload-activations or --memory-snapshot."
        )
    spec = MODELS[args.model]
    if args.n_layers is None:
        args.n_layers = spec["n_layers"]
    if args.complex_dim is None or args.model != "sccnn":
        args.complex_dim = spec["complex_dim"]
    return args


def load_dataset(name: str, data_dir: str, feature_dim: int):
    """Load a dataset's features, symmetric canonical edges and labels.

    Parameters
    ----------
    name : str
        Dataset name.
    data_dir : str
        Root data directory.
    feature_dim : int
        Keep the most frequent feature columns, or 0 for all.

    Returns
    -------
    tuple
        Features, symmetric edge index, labels, and the fixed split code
        (0/1/2) when the dataset ships one, else ``None``.
    """
    fixed = None
    if name == "cora_full":
        data = CoraFull(root=f"{data_dir}/graph/cocitation/CoraFull")[0]
    elif name == "coauthor_physics":
        data = Coauthor(root=f"{data_dir}/graph/coauthor", name="Physics")[0]
    elif name == "yelp":
        data = Yelp(root=f"{data_dir}/graph/GraphSAINT/Yelp")[0]
        fixed = torch.full((data.num_nodes,), -1, dtype=torch.long)
        for value, key in enumerate(("train_mask", "val_mask", "test_mask")):
            fixed[data[key]] = value
    else:
        data = HeterophilousGraphDataset(
            root=f"{data_dir}/graph/heterophilic", name=name
        )[0]
    x = data.x.float()
    if feature_dim:
        columns = torch.argsort((x != 0).sum(0), descending=True)[:feature_dim]
        x = x[:, columns.sort().values]
    edges = canonical_edges(data.edge_index, data.num_nodes)
    labels = (
        data.y.float() if DATASETS[name].get("multilabel") else data.y.long()
    )
    return x, torch.cat([edges, edges.flip(0)], dim=1), labels, fixed


def drop_crossing_edges(edge_index, num_nodes, num_parts, distributed, me):
    """Keep only the edges inside the parts of a METIS partition (ablation).

    Rank 0 partitions and broadcasts, so every process drops the same
    edges. A clique or ring with vertices in two parts has an edge between
    them, so no lifted cell spans parts.

    Returns
    -------
    tuple[torch.Tensor, float]
        The kept edge index and the share of edges dropped.
    """
    part = torch.empty(num_nodes, dtype=torch.long)
    if me == 0:
        part = partition_nodes(edge_index, num_nodes, num_parts, "metis")
    if distributed:
        device = "cuda" if dist.get_backend() == "nccl" else "cpu"
        shared = part.to(device)
        dist.broadcast(shared, src=0)
        part = shared.cpu()
    keep = part[edge_index[0]] == part[edge_index[1]]
    return edge_index[:, keep], 1.0 - keep.float().mean().item()


def split_masks(
    labels, name: str, data_dir: str, data_seed: int, train_prop: float
):
    """Return TopoBench's random split as a node-level code (0/1/2).

    Parameters
    ----------
    labels : torch.Tensor
        Node labels.
    name : str
        Dataset name, used for the split directory.
    data_dir : str
        Root data directory.
    data_seed : int
        Split fold, as ``dataset.split_params.data_seed``.
    train_prop : float
        Training proportion.

    Returns
    -------
    torch.Tensor
        0 for train, 1 for validation, 2 for test.
    """
    split = random_splitting(
        labels,
        {
            "data_seed": data_seed,
            "data_split_dir": f"{data_dir}/data_splits/{name}",
            "train_prop": train_prop,
        },
    )
    code = torch.full((labels.size(0),), -1, dtype=torch.long)
    for value, key in enumerate(("train", "valid", "test")):
        code[torch.as_tensor(split[key])] = value
    return code


def build_model(
    args, in_channels: int, num_classes: int, dtype
) -> SCNNodeClassifier:
    """Build the SCN with identical initial weights in every mode and process.

    Returns
    -------
    SCNNodeClassifier
        Model in the requested dtype.
    """
    torch.manual_seed(args.seed)
    hidden = args.hidden or DATASETS[args.dataset]["hidden"]
    if args.model == "edhnn":
        model = EDHNNNodeClassifier(
            in_channels, hidden, num_classes, args.n_layers, args.dropout
        )
    else:
        classes = {
            "scn": SCNNodeClassifier,
            "sccnn": SCCNNNodeClassifier,
            "cwn": CWNNodeClassifier,
        }
        model = classes[args.model](
            in_channels, hidden, num_classes, args.n_layers
        )
    model.feature_encoder.encoder_first = bool(args.encoder_first)
    for module in model.feature_encoder.modules():  # projection dropout only
        if isinstance(module, torch.nn.Dropout):
            module.p = args.proj_dropout
    return model.to(dtype)


def reference_batch(args, x, edge_index, labels, dtype):
    """Lift the whole graph with the model's TopoBench lifting.

    With ``--encoder-first`` no input features are lifted
    (``feature_lifting=None``), exactly as the TopoBench pipeline runs with
    ``encoder_first=true``.

    Returns
    -------
    Data
        Lifted batch cast to ``dtype``.
    """
    lift = None if args.encoder_first else "ProjectionSum"
    if args.model == "edhnn":  # hyperedge features are never read
        batch = build_hypergraph_reference_batch(x, edge_index, labels)
        return cast_hypergraph_batch(batch, dtype)
    if args.model == "cwn" and args.cwn_cells == "cycles":
        batch = build_cycle_reference_batch(
            x, edge_index, labels, args.max_cycle_length, lift
        )
        return cast_ring_batch(batch, dtype)
    if args.model == "cwn":
        batch = build_ring_reference_batch(
            x, edge_index, labels, args.ring_length, feature_lifting=lift
        )
        return cast_ring_batch(batch, dtype)
    if args.model == "sccnn":
        batch = build_clique_reference_batch(
            x, edge_index, labels, args.complex_dim, feature_lifting=lift
        )
        return cast_clique_batch(batch, dtype)
    batch = build_reference_batch(x, edge_index, labels, feature_lifting=lift)
    return cast_batch(batch, dtype)


class FullGraph:
    """Full-graph forward: TopoBench's lifting and the real model modules."""

    def __init__(
        self, model, x, edge_index, labels, code, device, dtype, args
    ):
        start = time.perf_counter()
        self.batch = reference_batch(args, x, edge_index, labels, dtype).to(
            device
        )
        self.batch["x_0"] = self.batch["x_0"].to(dtype)
        self.lift_seconds = time.perf_counter() - start
        self.timings = {"lift_seconds": self.lift_seconds}
        self.model = model
        self.labels = labels.to(device)
        self.code = code.to(device)
        self.counts = [
            int(self.batch[f"batch_{r}"].size(0))
            for r in range(3)
            if f"batch_{r}" in self.batch
        ]

    def __call__(self):
        # Shallow copy: the encoder swaps in new tensors, the inputs stay intact
        # and are not duplicated on the GPU.
        return self.model(copy.copy(self.batch))


_CYCLE_BASES = {}


def uses_cycle_basis(args) -> bool:
    """Whether the run's complex is TopoBench's cycle basis (CWN).

    Returns
    -------
    bool
        ``True`` for ``--model cwn --cwn-cells cycles``.
    """
    return (
        args is not None and args.model == "cwn" and args.cwn_cells == "cycles"
    )


def shared_cycle_basis(args, edge_index, num_nodes):
    """The graph's cycle basis, lifted once on rank 0 and cached on disk.

    The basis depends on the edge order, so the cache file is keyed by a
    hash of ``edge_index``. Rank 0 writes it; the other processes wait for
    the file (no collective, so a long lifting cannot time one out).
    Repeated calls in a process return the loaded tensor.

    Returns
    -------
    tuple[torch.Tensor, float, bool]
        ``(C, K)`` cycles padded with ``-1``, seconds this process spent
        (lifting or waiting and loading), and whether rank 0 lifted the
        graph in this run (``False`` when the cache already existed).
    """
    edge_index = edge_index.cpu().contiguous()
    digest = hashlib.sha1(edge_index.numpy().tobytes()).hexdigest()[:16]
    path = (
        Path(args.data_dir)
        / "cycle_basis"
        / f"{args.dataset}_n{num_nodes}_L{args.max_cycle_length}_{digest}.pt"
    )
    if path in _CYCLE_BASES:
        return _CYCLE_BASES[path]
    me = dist.get_rank() if dist.is_initialized() else 0
    start = time.perf_counter()
    lifted = False
    if me == 0 and not path.exists():
        cycles = cycle_basis_cells(
            edge_index, num_nodes, args.max_cycle_length
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(cycles, partial)
        partial.replace(path)  # atomic: readers never see a partial file
        lifted = True
    while not path.exists():
        time.sleep(2)
    cycles = torch.load(path)
    _CYCLE_BASES[path] = (cycles, time.perf_counter() - start, lifted)
    return _CYCLE_BASES[path]


class Distributed:
    """This process's share of the halo-distributed forward."""

    def __init__(
        self,
        model,
        x,
        edge_index,
        labels,
        code,
        part,
        device,
        dtype,
        encoder_first=False,
        args=None,
    ):
        num_nodes = x.size(0)
        edges = canonical_edges(edge_index, num_nodes)
        architecture = "scn" if args is None else args.model
        spec = MODELS[architecture]
        cells, cycle_timings = None, {}
        if uses_cycle_basis(args):
            cells, seconds, lifted = shared_cycle_basis(
                args, edge_index, num_nodes
            )
            cycle_timings = {
                "cycle_basis_seconds": seconds,
                "cycle_basis_lifted": lifted,
                "cycle_basis_cells": cells.size(0),
            }
        self.plan = build_local_plan(
            edges,
            part,
            num_nodes,
            device,
            dtype,
            complex_dim=2 if args is None else args.complex_dim,
            domain=spec["domain"],
            max_length=4 if args is None else args.ring_length,
            cells=cells,
        )
        self.plan.timings.update(cycle_timings)
        start = time.perf_counter()
        self.forward = DistributedModel(
            model,
            self.plan,
            x,
            num_nodes,
            device,
            dtype,
            encoder_first=encoder_first,
            architecture=architecture,
            keep_stages=False,  # only the logits are read
        )
        key = (
            "encoder_setup_seconds"
            if encoder_first
            else "feature_lift_seconds"
        )
        self.plan.timings[key] = time.perf_counter() - start
        self.setup_bytes_sent = sum(self.plan.traffic.sent.values())
        self.plan.traffic.reset()
        self.timings = self.plan.timings
        core = self.plan.shard.core
        self.nodes = core.to(device)
        self.labels = labels[core].to(device)
        self.code = code[core].to(device)
        self.counts = [cells.size(0) for cells in self.plan.shard.owned]

    def __call__(self):
        return self.forward()


class OneGPU:
    """One GPU: every part lifted in succession, then either the input
    encoder streamed by part (``stream``) or evaluated from node features
    (``first``, encoder-first)."""

    def __init__(
        self,
        model,
        x,
        edge_index,
        labels,
        code,
        parts,
        weight,
        device,
        dtype,
        kind="stream",
    ):
        num_nodes = x.size(0)
        self.timings = {}
        start = time.perf_counter()
        weights = (
            None
            if weight == "none"
            else vertex_weights(edge_index, num_nodes, "cells")
        )
        part = partition_nodes(
            edge_index, num_nodes, parts, "metis", node_weight=weights
        )
        self.timings["partition_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        plan = build_halo_plan(edge_index, num_nodes, part)
        self.timings["lift_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        if kind == "first":
            self.forward = EncoderFirstSCN(model, plan, x, device, dtype)
            self.host_feature_bytes = 0
            self.timings["encoder_setup_seconds"] = time.perf_counter() - start
        else:
            self.forward = StreamedSCN(model, plan, x, device, dtype)
            self.host_feature_bytes = sum(
                f.numel() * f.element_size() for f in self.forward.features
            )
            self.timings["feature_lift_seconds"] = time.perf_counter() - start
        nodes = plan.cells(0)[:, 0]
        self.nodes = nodes.to(device)
        self.labels = labels[nodes].to(device)
        self.code = code[nodes].to(device)
        self.counts = [plan.num_cells(r) for r in range(3)]

    def __call__(self):
        return self.forward()


def gpu_peak(device: torch.device) -> int:
    """Peak allocated GPU bytes since the last ``reset_gpu_peak``.

    With managed memory this may exceed the GPU's capacity.

    Returns
    -------
    int
        Bytes (0 on the CPU).
    """
    if device.type != "cuda":
        return 0
    if managed.enabled():
        return managed.peak_bytes()
    return torch.cuda.max_memory_allocated(device)


def reset_gpu_peak(device: torch.device) -> None:
    """Restart the peak statistic at the current allocation."""
    if device.type != "cuda":
        return
    if managed.enabled():
        managed.reset_peak()
    else:
        torch.cuda.reset_peak_memory_stats(device)


def device_used(device: torch.device) -> int:
    """Bytes the GPU holds right now (all processes, cache included).

    Returns
    -------
    int
        Total minus free device memory (0 on the CPU).
    """
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    return total - free


def reduce_sum(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    """Sum a tensor across processes when distributed.

    Returns
    -------
    torch.Tensor
        Summed value.
    """
    if distributed:
        value = value.clone()
        dist.all_reduce(value)
    return value


def evaluate(
    runner, distributed: bool, metric: str, num_classes: int, splits=(1, 2)
) -> tuple:
    """Return the metric on each requested split (0 train, 1 val, 2 test).

    Returns
    -------
    tuple[float, ...]
        One metric per split, in order.
    """
    with torch.no_grad():
        logits = runner()["logits"]
    if metric in COUNTABLE:  # sum per-node counts instead of gathering
        counts = torch.stack(
            [
                metric_counts(
                    metric,
                    logits[runner.code == split],
                    runner.labels[runner.code == split],
                )
                for split in splits
            ]
        )
        counts = reduce_sum(counts, distributed)
        return tuple(metric_from_counts(metric, row) for row in counts)
    out = []
    for split in splits:
        mask = runner.code == split
        chunk_logits, chunk_labels = logits[mask], runner.labels[mask]
        if distributed:
            chunk_logits, chunk_labels = (
                gather_rows(chunk_logits),
                gather_rows(chunk_labels),
            )
        out.append(
            metric_value(metric, chunk_logits, chunk_labels, num_classes)
        )
    return tuple(out)


def supervised_loss(logits, labels, mask, count, multilabel) -> torch.Tensor:
    """Mean training loss over all processes' supervised rows.

    Cross-entropy per node, or binary cross-entropy per node and label
    (TopoBench's ``BCE`` for multilabel classification), summed locally and
    divided by the global count, so summed gradients are the full-graph ones.

    Returns
    -------
    torch.Tensor
        This process's share of the global mean loss.
    """
    if multilabel:
        total = F.binary_cross_entropy_with_logits(
            logits[mask], labels[mask], reduction="sum"
        )
        return total / (count * labels.size(1))
    return F.cross_entropy(logits[mask], labels[mask], reduction="sum") / count


def train(
    args,
    runner,
    model,
    num_classes,
    distributed,
    device,
    eval_runner=None,
    run=None,
    residency=None,
) -> dict:
    """Run the paper's full-graph training protocol.

    For inductive datasets ``runner`` covers the training graph and
    ``eval_runner`` the full graph used for validation and test. Each check
    can then also record the training-node metric in both graphs
    (``--train-diagnostics``), which separates a train/test structure shift
    from under- or overfitting. With ``residency``, only the runner in use
    keeps its structure on the GPU (``"train"`` or ``"eval"``).

    Returns
    -------
    dict
        History, best checkpoint metrics and timings.
    """

    def use(name: str) -> float:
        # Make one runner resident; return the seconds the swap took.
        if residency is None:
            return 0.0
        start = time.perf_counter()
        residency.use(name)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - start

    spec = DATASETS[args.dataset]
    inductive = eval_runner is not None and eval_runner is not runner
    eval_runner = eval_runner or runner
    multilabel = bool(spec.get("multilabel"))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=spec["lr"] if args.lr is None else args.lr,
        weight_decay=spec["wd"]
        if args.weight_decay is None
        else args.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step, gamma=args.lr_gamma
        )
        if args.lr_step > 0
        else None
    )
    metric = spec["metric"]
    use("train")
    train_mask = runner.code == 0
    train_count = reduce_sum(train_mask.sum(), distributed).item()
    history, checks = [], []
    best = {"val": float("-inf")}
    bad_checks = 0
    offload = (
        OffloadActivations()
        if args.offload_activations and device.type == "cuda"
        else None
    )
    peak_overall = 0

    def phase_peak(reset: bool) -> int:
        # Peak allocated bytes since the last reset; optionally start anew.
        nonlocal peak_overall
        peak = gpu_peak(device)
        peak_overall = max(peak_overall, peak)
        if reset:
            reset_gpu_peak(device)
        return peak

    wall_start = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        swap_seconds = use("train")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        phase_peak(reset=True)
        start = time.perf_counter()
        with offload if offload is not None else contextlib.nullcontext():
            logits = runner()["logits"]
            loss = supervised_loss(
                logits, runner.labels, train_mask, train_count, multilabel
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if distributed:
            all_reduce_gradients(model)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "loss": reduce_sum(loss.detach(), distributed).item(),
                "seconds": seconds,
                "lr": lr,
                "offloaded_bytes": offload.reset() if offload else 0,
                "step_peak_bytes": phase_peak(reset=False),
                "device_used_bytes": device_used(device),
                "swap_seconds": swap_seconds,
            }
        )
        if not distributed or dist.get_rank() == 0:
            row = history[-1]
            print(
                f"epoch {epoch} loss {row['loss']:.6f} {seconds:.2f} s "
                f"step peak {row['step_peak_bytes'] / 1e9:.1f} GB "
                f"GPU used {row['device_used_bytes'] / 1e9:.1f} GB",
                flush=True,
            )
        if run is not None:
            run.log(
                {
                    "train/loss": history[-1]["loss"],
                    "lr": lr,
                    "time/epoch_seconds": seconds,
                },
                step=epoch,
            )
        if epoch % args.val_every:
            continue
        model.eval()
        phase_peak(reset=True)
        eval_start = time.perf_counter()
        swap_seconds = use("eval")
        diagnostics = args.train_diagnostics
        scores = evaluate(
            eval_runner,
            distributed,
            metric,
            num_classes,
            splits=(0, 1, 2) if diagnostics else (1, 2),
        )
        val, test = scores[-2:]
        eval_seconds = time.perf_counter() - eval_start
        check = {
            "epoch": epoch,
            "val": val,
            "test": test,
            "eval_seconds": eval_seconds,
            "swap_seconds": swap_seconds,
            "eval_peak_bytes": phase_peak(reset=False),
            "device_used_bytes": device_used(device),
        }
        logged = {}
        if diagnostics:
            check["train"] = logged[f"train/{metric}"] = scores[0]
            if inductive:
                # Same training nodes, evaluated inside the training graph.
                use("train")
                (check["train_in_train_graph"],) = evaluate(
                    runner, distributed, metric, num_classes, splits=(0,)
                )
                logged[f"train/{metric}_in_train_graph"] = check[
                    "train_in_train_graph"
                ]
        check["elapsed_seconds"] = time.perf_counter() - wall_start
        elapsed = check["elapsed_seconds"]
        checks.append(check)
        if run is not None:
            run.log(
                {
                    f"val/{metric}": val,
                    f"test/{metric}": test,
                    **logged,
                    "time/eval_seconds": eval_seconds,
                    "time/elapsed_seconds": elapsed,
                },
                step=epoch,
            )
        if val > best["val"]:
            best = dict(check)
            bad_checks = 0
            if run is not None:
                run.summary.update(
                    {f"best/{key}": value for key, value in best.items()}
                )
        else:
            bad_checks += 1
            if bad_checks >= args.patience:
                break
    return {
        "history": history,
        "checks": checks,
        "best": best,
        "train_wall_seconds": time.perf_counter() - wall_start,
        "peak_bytes": max(peak_overall, phase_peak(reset=False)),
    }


def run_check(
    args, x, edge_index, labels, code, part, num_classes, device
) -> dict:
    """Compare the distributed run with the full graph step by step (rank 0).

    Returns
    -------
    dict
        Max differences of logits, gradients and per-step losses.
    """
    dtype = torch.float64
    args.proj_dropout = 0.0
    args.dropout = 0.0
    # Both arms lift features in float32 (as ProjectionSum does) but sum in a
    # different order. On a 1/256 grid those sums are exact in any order, so
    # the check isolates the distributed computation from input rounding.
    x = torch.round(x * 256) / 256
    me = dist.get_rank()
    model = build_model(args, x.size(1), num_classes, dtype).to(device)
    runner = Distributed(
        model,
        x,
        edge_index,
        labels,
        code,
        part,
        device,
        dtype,
        encoder_first=args.encoder_first,
        args=args,
    )
    spec = DATASETS[args.dataset]
    multilabel = bool(spec.get("multilabel"))
    lr = spec["lr"] if args.lr is None else args.lr
    reference = None
    if me == 0:
        full_model = build_model(args, x.size(1), num_classes, dtype).to(
            device
        )
        reference = FullGraph(
            full_model, x, edge_index, labels, code, device, dtype, args
        )
        full_opt = torch.optim.Adam(full_model.parameters(), lr=lr)
        full_train = reference.code == 0
        full_count = int(full_train.sum())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_mask = runner.code == 0
    train_count = reduce_sum(train_mask.sum(), True).item()
    result = {"steps": []}
    for step in range(args.check_steps):
        logits = runner()["logits"]
        loss = supervised_loss(
            logits, runner.labels, train_mask, train_count, multilabel
        )
        optimizer.zero_grad()
        loss.backward()
        all_reduce_gradients(model)
        nodes, node_logits = (
            gather_rows(runner.nodes),
            gather_rows(logits.detach()),
        )
        dist_loss = reduce_sum(loss.detach(), True).item()
        if me == 0:
            full_logits = reference()["logits"]
            full_loss = supervised_loss(
                full_logits,
                reference.labels,
                full_train,
                full_count,
                multilabel,
            )
            full_opt.zero_grad()
            full_loss.backward()
            row = {
                "step": step,
                "loss_full": full_loss.item(),
                "loss_dist": dist_loss,
                "max_abs_logit": float(full_logits.detach().abs().max()),
                "max_logit_diff": float(
                    (full_logits.detach()[nodes] - node_logits).abs().max()
                ),
                "max_grad_diff": max(
                    float((a.grad - b.grad).abs().max())
                    for a, b in zip(
                        full_model.parameters(),
                        model.parameters(),
                        strict=True,
                    )
                ),
            }
            result["steps"].append(row)
            print(row, flush=True)
            full_opt.step()
        optimizer.step()
        if args.check_sync:
            with torch.no_grad():
                pairs = zip(
                    model.parameters(),
                    full_model.parameters() if me == 0 else model.parameters(),
                    strict=True,
                )
                for mine, theirs in pairs:
                    if me == 0:
                        mine.copy_(theirs)
                    dist.broadcast(mine, src=0)
    return result


def training_subgraph(x, edge_index, labels, code):
    """Inductive training graph: the subgraph induced on training nodes.

    Matches TopoBench's ``load_inductive_node_splits``.

    Returns
    -------
    tuple
        Features, edges, labels and an all-training code, relabelled.
    """
    nodes = (code == 0).nonzero().flatten()
    relabel = torch.full((code.numel(),), -1, dtype=torch.long)
    relabel[nodes] = torch.arange(nodes.numel())
    keep = (relabel[edge_index[0]] >= 0) & (relabel[edge_index[1]] >= 0)
    edges = relabel[edge_index[:, keep]]
    return (
        x[nodes],
        edges,
        labels[nodes],
        torch.zeros(nodes.numel(), dtype=torch.long),
    )


def partition_weights(args, edge_index, num_nodes):
    """Cell-weighted METIS vertex weights for the model's complex.

    Nodes, edges and triangles are split over their vertices; rings and
    basis cycles (CWN) and tetrahedra (SCCNN, dimension 3) count fully at
    their owner.

    Returns
    -------
    torch.Tensor or None
        Integer weights, or ``None`` for unweighted METIS.
    """
    if args.node_weight == "none":
        return None
    if args.model == "edhnn":  # work per hyperedge: its deg + 1 members
        edges = canonical_edges(edge_index, num_nodes)
        return 1 + torch.bincount(edges.flatten(), minlength=num_nodes)
    owned = None
    if uses_cycle_basis(args):  # a cycle is owned by its walk's start
        cycles, _, _ = shared_cycle_basis(args, edge_index, num_nodes)
        owned = anchor_counts(cycles, num_nodes)
    elif args.model == "cwn" or (
        args.model == "sccnn" and args.complex_dim >= 3
    ):
        edges = canonical_edges(edge_index, num_nodes)
        if args.model == "cwn":
            owned = owned_counts(edges, num_nodes, "rings", args.ring_length)
        else:
            owned = owned_counts(edges, num_nodes, "cliques", 4)
    return vertex_weights(edge_index, num_nodes, "cells", owned_top=owned)


def shared_partition(edge_index, num_nodes, world, args, me, device):
    """Partition on rank 0 with cell-weighted METIS and broadcast it.

    Returns
    -------
    torch.Tensor
        Worker id of every node, on the CPU.
    """
    part = torch.empty(num_nodes, dtype=torch.long, device=device)
    if me == 0:
        weights = partition_weights(args, edge_index, num_nodes)
        part.copy_(
            partition_nodes(
                edge_index, num_nodes, world, "metis", node_weight=weights
            )
        )
    dist.broadcast(part, src=0)
    return part.cpu()


def make_runner(args, model, graph, part, device, dtype, distributed):
    """Build the forward runner for one graph in the requested mode.

    Returns
    -------
    object
        Runner exposing ``__call__``, ``labels``, ``code``, ``counts``.
    """
    x, edge_index, labels, code = graph
    if distributed:
        return Distributed(
            model,
            x,
            edge_index,
            labels,
            code,
            part,
            device,
            dtype,
            encoder_first=args.encoder_first,
            args=args,
        )
    if args.mode in ("stream", "first"):
        if args.model != "scn":
            raise NotImplementedError("stream/first modes are SCN-only.")
        return OneGPU(
            model,
            x,
            edge_index,
            labels,
            code,
            args.parts,
            args.node_weight,
            device,
            dtype,
            kind=args.mode,
        )
    return FullGraph(model, x, edge_index, labels, code, device, dtype, args)


def model_tag(args) -> str:
    """Model suffix for output names (empty for SCN, the original model).

    Returns
    -------
    str
        ``""`` or ``"_<model>"``.
    """
    tag = "" if args.model == "scn" else f"_{args.model}"
    if uses_cycle_basis(args):
        tag = "_cwn_cycles"
    if args.drop_crossing:
        tag += f"_drop{args.drop_crossing}"
    return tag


def main() -> None:
    """Entry point."""
    args = parse_args()
    TorchDistBoundaryOperator.chunk_bytes = int(args.operator_chunk_mb * 2**20)
    if args.managed_memory and torch.cuda.is_available():
        managed.enable()  # before any CUDA allocation
    distributed = args.mode in ("dist", "check")
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        me, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        me, world, local = 0, 1, 0
    device = torch.device(
        f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    snapshot = None
    if args.memory_snapshot and device.type == "cuda":
        Path(args.memory_snapshot).mkdir(parents=True, exist_ok=True)
        torch.cuda.memory._record_memory_history(max_entries=200_000)

        def snapshot(tag: str) -> None:
            torch.cuda.memory._dump_snapshot(
                f"{args.memory_snapshot}/rank{me}_{tag}.pickle"
            )

    dtype = getattr(torch, args.dtype)
    spec = DATASETS[args.dataset]

    if distributed and me != 0:
        dist.barrier()  # let rank 0 download, process and write split files
    x, edge_index, labels, fixed = load_dataset(
        args.dataset, args.data_dir, args.feature_dim
    )
    if spec.get("split") == "fixed":
        code = fixed
    else:
        code = split_masks(
            labels,
            args.dataset,
            args.data_dir,
            args.data_seed,
            spec["train_prop"],
        )
    if distributed and me == 0:
        dist.barrier()
    if args.drop_crossing:
        edge_index, args.dropped_edge_share = drop_crossing_edges(
            edge_index, x.size(0), args.drop_crossing, distributed, me
        )
        if me == 0:
            print(
                f"drop-crossing {args.drop_crossing}: dropped "
                f"{args.dropped_edge_share:.4f} of the edges",
                flush=True,
            )
    run = None
    if args.wandb_project and me == 0 and args.mode != "check":
        import wandb

        Path(args.out).mkdir(parents=True, exist_ok=True)
        effective = {
            "lr": spec["lr"] if args.lr is None else args.lr,
            "weight_decay": spec["wd"]
            if args.weight_decay is None
            else args.weight_decay,
            "hidden": args.hidden or spec["hidden"],
        }
        run = wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.wandb_name,
            config={**vars(args), **effective, "world": world},
            dir=args.out,
        )
    num_classes = (
        labels.size(1) if spec.get("multilabel") else int(labels.max()) + 1
    )
    graphs = {"eval": (x, edge_index, labels, code)}
    if spec.get("inductive"):
        graphs["train"] = training_subgraph(x, edge_index, labels, code)

    if distributed and uses_cycle_basis(args):
        for gx, gedges, _, _ in graphs.values():  # every process waits here
            shared_cycle_basis(args, gedges, gx.size(0))
    parts = {}
    partition_seconds = 0.0
    if distributed:
        start = time.perf_counter()
        for key, (gx, gedges, _, _) in graphs.items():
            parts[key] = shared_partition(
                gedges, gx.size(0), world, args, me, device
            )
        partition_seconds = time.perf_counter() - start
    part = parts.get("eval")

    if args.mode == "check":
        result = run_check(
            args, x, edge_index, labels, code, part, num_classes, device
        )
        report = {"mode": "check", "world": world, **result}
    else:
        model = build_model(args, x.size(1), num_classes, dtype).to(device)
        torch.manual_seed(args.seed + 1000 * me)  # dropout stream per process
        setup_start = time.perf_counter()
        setup_seconds, setup_bytes = 0.0, 0
        phase = "setup"
        residency = (
            Residency()
            if args.park_idle_graph and len(graphs) > 1
            and device.type == "cuda"
            else None
        )  # fmt: skip
        parked_bytes = {}
        try:
            runners = {}
            for key, graph in graphs.items():
                runners[key] = make_runner(
                    args,
                    model,
                    graph,
                    parts.get(key),
                    device,
                    dtype,
                    distributed,
                )
                if residency is not None:  # build the next without it
                    parked_bytes[key] = residency.add(key, runners[key])
            runner = runners.get("train", runners["eval"])
            eval_runner = runners["eval"]
            setup_seconds = time.perf_counter() - setup_start
            setup_bytes = gpu_peak(device)
            reset_gpu_peak(device)
            phase = "train"
            outcome = train(
                args,
                runner,
                model,
                num_classes,
                distributed,
                device,
                eval_runner=eval_runner,
                run=run,
                residency=residency,
            )
        except torch.cuda.OutOfMemoryError:
            if snapshot is not None:
                snapshot(f"oom_{phase}")
            if run is not None:
                run.summary.update({"oom": True, "oom_phase": phase})
                run.finish(exit_code=1)
            if distributed:
                raise  # torchrun tears the group down; the log records it
            report = {
                "mode": args.mode,
                "world": world,
                "oom": True,
                "oom_phase": phase,
                "setup_seconds": setup_seconds
                or time.perf_counter() - setup_start,
                "setup_peak_gpu_bytes": setup_bytes,
                "peak_before_oom_bytes": gpu_peak(device),
                "gpu_total_bytes": torch.cuda.get_device_properties(
                    device
                ).total_memory,
                "args": vars(args),
            }
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            label = args.parts if args.mode in ("stream", "first") else world
            name = f"{args.dataset}{model_tag(args)}_{args.mode}_P{label}_seed{args.data_seed}_{args.dtype}.json"
            (out / name).write_text(json.dumps(report, indent=1))
            print(f"OOM during {phase}; wrote {out / name}", flush=True)
            return
        train_peak = max(outcome.get("peak_bytes", 0), gpu_peak(device))
        traffic = runner.plan.traffic.sent if distributed else {}
        local = {
            "rank": me,
            "cells": runner.counts,
            "eval_cells": eval_runner.counts,
            "eval_timings": eval_runner.timings,
            "setup_seconds": setup_seconds,
            "setup_peak_gpu_bytes": setup_bytes,
            "train_peak_gpu_bytes": train_peak,
            "cpu_max_rss_kb": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            "bytes_sent_forward_total": sum(traffic.values()),
            "bytes_sent_setup": runner.setup_bytes_sent if distributed else 0,
            "timings": runner.timings,
            "host_feature_bytes": getattr(runner, "host_feature_bytes", 0),
            "parked_bytes": parked_bytes,
            "gpu_total_bytes": torch.cuda.get_device_properties(
                device
            ).total_memory
            if device.type == "cuda"
            else 0,
            "managed_reserved_bytes": managed.reserved_bytes()
            if managed.enabled()
            else 0,
        }
        if distributed:
            gathered = [None] * world
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]
        epochs = outcome["history"]
        report = {
            "mode": args.mode,
            "world": world,
            "partition_seconds": partition_seconds,
            "num_forward_calls": len(epochs) + len(outcome["checks"]),
            "processes": gathered,
            **outcome,
            "mean_epoch_seconds": sum(e["seconds"] for e in epochs[1:])
            / max(len(epochs) - 1, 1),
        }
    if snapshot is not None:
        snapshot("end")
    if me == 0:
        report["args"] = vars(args)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        parts = args.parts if args.mode in ("stream", "first") else world
        name = f"{args.dataset}{model_tag(args)}_{args.mode}_P{parts}_seed{args.data_seed}_{args.dtype}.json"
        (out / name).write_text(json.dumps(report, indent=1))
        best = report.get("best")
        print(
            f"wrote {out / name}" + (f" best={best}" if best else ""),
            flush=True,
        )
        if run is not None:
            processes = report["processes"]
            cycle_basis = {
                key: value
                for key, value in processes[0]["timings"].items()
                if key.startswith("cycle_basis")
            }  # rank 0's: lifting time when it lifted in this run
            run.summary.update(
                {
                    **cycle_basis,
                    "stopped_epoch": report["history"][-1]["epoch"],
                    "mean_epoch_seconds": report["mean_epoch_seconds"],
                    "train_wall_seconds": report["train_wall_seconds"],
                    "partition_seconds": report["partition_seconds"],
                    "setup_seconds_max": max(
                        p["setup_seconds"] for p in processes
                    ),
                    "train_peak_gpu_gb_max": max(
                        p["train_peak_gpu_bytes"] for p in processes
                    )
                    / 2**30,
                    "setup_peak_gpu_gb_max": max(
                        p["setup_peak_gpu_bytes"] for p in processes
                    )
                    / 2**30,
                }
            )
            run.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
