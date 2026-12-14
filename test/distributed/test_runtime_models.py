"""Real ``torch.distributed`` runtime (gloo, 3 CPU processes) vs TopoBench's full graph.

For SCN, SCCNN (with tetrahedra), CWN (rings, and TopoBench's cycle basis
lifted once and partitioned) and EDHNN (one-hop hypergraph), each process
builds only its own piece of the complex, and the gathered logits and
all-reduced gradients must equal the full-graph ones.
"""

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from topobench.distributed.cwn import (
    CWNNodeClassifier,
    build_cycle_reference_batch,
    build_ring_reference_batch,
    cast_ring_batch,
)
from topobench.distributed.cycles import cycle_basis_cells
from topobench.distributed.edhnn import (
    EDHNNNodeClassifier,
    build_hypergraph_reference_batch,
    cast_hypergraph_batch,
)
from topobench.distributed.halo import canonical_edges, partition_nodes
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

WORLD = 3


def _graph():
    generator = torch.Generator().manual_seed(5)
    num_nodes = 36
    pairs = torch.combinations(torch.arange(num_nodes), 2)
    keep = torch.rand(pairs.size(0), generator=generator) < 0.18
    edges = canonical_edges(pairs[keep].t(), num_nodes)
    x = torch.round(torch.randn(num_nodes, 5, generator=generator) * 256) / 256
    y = torch.randint(0, 3, (num_nodes,), generator=generator)
    return x, edges, y


def _setup(model_name, encoder_first, x, edge_index, y):
    torch.manual_seed(0)
    lift = None if encoder_first else "ProjectionSum"
    if model_name == "scn":
        model = SCNNodeClassifier(x.size(1), 6, 3, 1)
        batch = cast_batch(
            build_reference_batch(x, edge_index, y, feature_lifting=lift),
            torch.float64,
        )
        plan_args = dict(complex_dim=2)
    elif model_name == "sccnn":
        model = SCCNNNodeClassifier(x.size(1), 6, 3)
        batch = cast_clique_batch(
            build_clique_reference_batch(x, edge_index, y, 3, lift),
            torch.float64,
        )
        plan_args = dict(complex_dim=3)
    elif model_name == "cwn":
        model = CWNNodeClassifier(x.size(1), 6, 3, 2)
        batch = cast_ring_batch(
            build_ring_reference_batch(x, edge_index, y, 4, 1, lift),
            torch.float64,
        )
        plan_args = dict(domain="cell", max_length=4)
    elif model_name == "cwn_cycles":  # cycle basis lifted once, partitioned
        model = CWNNodeClassifier(x.size(1), 6, 3, 2)
        batch = cast_ring_batch(
            build_cycle_reference_batch(x, edge_index, y, 6, lift),
            torch.float64,
        )
        cells = cycle_basis_cells(edge_index, x.size(0), 6)
        plan_args = dict(domain="cell", cells=cells)
    else:
        model = EDHNNNodeClassifier(x.size(1), 6, 3, 1, dropout=0.0)
        batch = cast_hypergraph_batch(
            build_hypergraph_reference_batch(x, edge_index, y), torch.float64
        )
        plan_args = dict(domain="hypergraph", complex_dim=1)
    model = model.double()
    model.feature_encoder.encoder_first = encoder_first
    return model, batch, plan_args


def _worker(rank, port, model_name, encoder_first, queue, chunk_bytes=None):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD,
    )
    try:
        torch.set_num_threads(1)
        if chunk_bytes is not None:  # split every up/down into channel groups
            TorchDistBoundaryOperator.chunk_bytes = chunk_bytes
        x, edges, y = _graph()
        edge_index = torch.cat([edges, edges.flip(0)], dim=1)
        part = partition_nodes(
            edges, x.size(0), WORLD, method="random", seed=1
        )
        model, batch, plan_args = _setup(
            model_name, encoder_first, x, edge_index, y
        )
        plan = build_local_plan(
            edges, part, x.size(0), torch.device("cpu"), torch.float64,
            **plan_args,
        )  # fmt: skip
        runner = DistributedModel(
            model,
            plan,
            x.double(),
            x.size(0),
            torch.device("cpu"),
            torch.float64,
            encoder_first=encoder_first,
            architecture=model_name.split("_")[0],
            keep_stages=chunk_bytes is None,
        )
        nodes = plan.shard.core
        logits = runner()["logits"]
        loss = F.cross_entropy(logits, y[nodes], reduction="sum") / x.size(0)
        loss.backward()
        all_reduce_gradients(model)
        all_logits = gather_rows(logits.detach())
        all_nodes = gather_rows(nodes)
        if rank == 0:
            reference, _, _ = _setup(
                model_name, encoder_first, x, edge_index, y
            )
            full = reference(batch.clone())["logits"]
            F.cross_entropy(full, y).backward()
            logit_gap = float(
                (full.detach()[all_nodes] - all_logits).abs().max()
            )
            grad_gap = max(
                float((a.grad - b.grad).abs().max())
                for a, b in zip(
                    reference.parameters(), model.parameters(), strict=True
                )
                if a.grad is not None
            )
            queue.put((logit_gap, grad_gap))
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


@pytest.mark.parametrize("encoder_first", [False, True])
@pytest.mark.parametrize(
    "model_name", ["scn", "sccnn", "cwn", "cwn_cycles", "edhnn"]
)
def test_runtime_matches_full_graph(model_name, encoder_first):
    context = mp.get_context("spawn")
    queue = context.SimpleQueue()
    mp.start_processes(
        _worker,
        args=(_free_port(), model_name, encoder_first, queue),
        nprocs=WORLD,
        join=True,
        start_method="spawn",
    )
    logit_gap, grad_gap = queue.get()
    assert logit_gap < 1e-10, logit_gap
    assert grad_gap < 1e-10, grad_gap


@pytest.mark.parametrize("model_name", ["sccnn", "cwn"])
def test_channel_groups_match_full_graph(model_name):
    """A tiny budget splits every ``up``/``down`` into many channel groups;
    the random parts differ in size, so the processes must agree on the
    number of groups (one exchange each)."""
    context = mp.get_context("spawn")
    queue = context.SimpleQueue()
    mp.start_processes(
        _worker,
        args=(_free_port(), model_name, True, queue, 64),
        nprocs=WORLD,
        join=True,
        start_method="spawn",
    )
    logit_gap, grad_gap = queue.get()
    assert logit_gap < 1e-10, logit_gap
    assert grad_gap < 1e-10, grad_gap
