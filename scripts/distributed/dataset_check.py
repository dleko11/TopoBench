"""Screen graphs for where exact full-graph training could beat Cluster-TNN.

Cluster-TNN partitions the graph with METIS into K clusters and lifts each
batch of q = 20 random clusters on its own, so a cell whose vertices fall in
two clusters is trained on only in epochs that draw both clusters together,
a share (q - 1) / (K - 1) of them. Exactness can only pay off where many
cells cross clusters and where the structure carries signal beyond the node
features. For each dataset this script reports

* size, label homophily of edges and the number of triangles (estimated from
  a uniform sample of edges on large graphs);
* the share of edges and of triangles that cross METIS clusters, at
  Cluster-TNN's cluster count (TopoBench's config default, where one exists)
  and at 25, 100 and 400 nodes per cluster, using the same partitioner;
* full-batch test scores of a features-only MLP, GCN and GraphSAGE on one
  GPU (two layers, width 256, early stopping on validation), as a measure of
  how much the structure adds.

One JSON line per dataset is appended to ``--out``.

    python scripts/distributed/dataset_check.py --data-dir datasets \
        --out logs/distributed/dataset_check.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
from torch_sparse import SparseTensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from topobench.distributed.halo import (  # noqa: E402
    canonical_edges,
    partition_nodes,
)

# Cluster counts from TopoBench's *_for_partitioning configs (Physics: the
# 2,000 clusters of our Cluster-TNN runs).
CTNN_PARTS = {
    "amazon_ratings": 128,
    "questions": 2048,
    "tolokers": 2048,
    "coauthor_physics": 2000,
    "flickr": 1000,
    "yelp": 7000,
    "reddit": 1500,
    "ogbn_products": 1500,
}
Q = 20
ORDER = [
    "tolokers",
    "minesweeper",
    "roman_empire",
    "amazon_ratings",
    "questions",
    "coauthor_physics",
    "flickr",
    "genius",
    "arxiv_year",
    "yelp",
    "pokec",
    "snap_patents",
    "reddit",
    "ogbn_products",
]
AUROC = {"minesweeper", "tolokers", "questions", "genius"}
LINKX_UTILS = (
    "https://raw.githubusercontent.com/CUAI/Non-Homophily-Large-Scale/"
    "master/data_utils.py"
)


@dataclass
class Graph:
    """A node-classification graph with canonical undirected edges."""

    name: str
    x: torch.Tensor
    y: torch.Tensor
    edges: torch.Tensor
    splits: list
    metric: str
    multilabel: bool = False


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="datasets")
    parser.add_argument("--out", default="logs/distributed/dataset_check.jsonl")
    parser.add_argument("--datasets", nargs="*", default=ORDER)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--sizes", type=int, nargs="*", default=[25, 100, 400])
    parser.add_argument("--triangle-sample", type=int, default=200_000)
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def even_quantile_labels(values: np.ndarray, classes: int) -> torch.Tensor:
    """Bin values into equally populated classes, as LINKX does for years.

    Parameters
    ----------
    values : np.ndarray
        One value per node.
    classes : int
        Number of classes.

    Returns
    -------
    torch.Tensor
        Class of every node.
    """
    label = np.full(values.shape[0], classes - 1, dtype=np.int64)
    lower = -np.inf
    for k in range(classes - 1):
        upper = np.quantile(values, (k + 1) / classes)
        label[(values >= lower) & (values < upper)] = k
        lower = upper
    return torch.from_numpy(label)


def random_splits(y: torch.Tensor, seeds: int) -> list:
    """Random 50/25/25 splits of the labelled nodes, one per seed.

    Parameters
    ----------
    y : torch.Tensor
        Labels; negative values mark unlabelled nodes.
    seeds : int
        Number of splits.

    Returns
    -------
    list
        ``(train, val, test)`` index tensors per seed.
    """
    labelled = (y >= 0).nonzero().view(-1)
    out = []
    for seed in range(seeds):
        order = torch.randperm(
            labelled.numel(), generator=torch.Generator().manual_seed(seed)
        )
        perm = labelled[order]
        a, b = perm.numel() // 2, 3 * perm.numel() // 4
        out.append((perm[:a], perm[a:b], perm[b:]))
    return out


def mask_splits(data, seeds: int) -> list:
    """Fixed masks (one column per split when two-dimensional).

    Parameters
    ----------
    data : torch_geometric.data.Data
        Graph with ``train_mask``, ``val_mask`` and ``test_mask``.
    seeds : int
        Number of splits.

    Returns
    -------
    list
        ``(train, val, test)`` index tensors per seed.
    """
    out = []
    for seed in range(seeds):
        masks = []
        for key in ("train_mask", "val_mask", "test_mask"):
            mask = data[key]
            mask = mask[:, seed] if mask.dim() == 2 else mask
            masks.append(mask.nonzero().view(-1))
        out.append(tuple(masks))
    return out


def linkx_mat(name: str, root: Path) -> dict:
    """Download (once) and read a LINKX ``.mat`` file from its Drive link.

    Parameters
    ----------
    name : str
        LINKX dataset key, e.g. ``pokec`` or ``snap-patents``.
    root : Path
        Directory for the file.

    Returns
    -------
    dict
        Contents of the ``.mat`` file.
    """
    path = root / f"{name.replace('-', '_')}.mat"
    if not path.exists():
        text = urllib.request.urlopen(LINKX_UTILS, timeout=60).read().decode()
        drive_id = re.search(rf"'{name}'\s*:\s*'([\w-]+)'", text).group(1)
        root.mkdir(parents=True, exist_ok=True)
        url = (
            "https://drive.usercontent.google.com/download"
            f"?id={drive_id}&export=download&confirm=t"
        )
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        with partial.open("rb") as handle:
            if handle.read(1) == b"<":  # an HTML page instead of the file
                partial.unlink()
                raise RuntimeError(f"Drive returned a web page for {name}")
        partial.rename(path)
    return scipy.io.loadmat(path)


def load(name: str, data_dir: str, seeds: int) -> Graph:
    """Load a dataset by name.

    Parameters
    ----------
    name : str
        Dataset name (see ``ORDER``).
    data_dir : str
        Root data directory.
    seeds : int
        Number of splits.

    Returns
    -------
    Graph
        Features, labels, canonical edges, splits and metric.
    """
    from torch_geometric import datasets as pyg

    metric = "auroc" if name in AUROC else "accuracy"
    graph_dir = Path(data_dir) / "graph"
    if name in ("tolokers", "minesweeper", "roman_empire", "amazon_ratings",
                "questions"):
        data = pyg.HeterophilousGraphDataset(
            root=str(graph_dir / "heterophilic"), name=name
        )[0]
        x, y, edge_index = data.x, data.y, data.edge_index
        splits = mask_splits(data, seeds)
    elif name == "coauthor_physics":
        data = pyg.Coauthor(root=str(graph_dir / "coauthor"), name="Physics")[0]
        x, y, edge_index = data.x, data.y, data.edge_index
        splits = random_splits(y, seeds)
    elif name in ("flickr", "yelp", "reddit"):
        cls = {"flickr": pyg.Flickr, "yelp": pyg.Yelp, "reddit": pyg.Reddit}
        sub = {"flickr": "GraphSAINT/Flickr", "yelp": "GraphSAINT/Yelp",
               "reddit": "Reddit"}
        data = cls[name](root=str(graph_dir / sub[name]))[0]
        x, y, edge_index = data.x, data.y, data.edge_index
        splits = mask_splits(data, seeds)
        if name == "yelp":
            return Graph(name, x.float(), y.float(),
                         canonical_edges(edge_index, x.size(0)), splits,
                         "f1_micro", multilabel=True)
    elif name == "genius":
        data = pyg.LINKXDataset(root=str(graph_dir / "linkx"), name="genius")[0]
        x, y, edge_index = data.x, data.y, data.edge_index
        splits = random_splits(y, seeds)
    elif name in ("arxiv_year", "ogbn_products"):
        import ogb.nodeproppred.dataset_pyg as ogb_pyg
        from ogb.nodeproppred import PygNodePropPredDataset

        # OGB asks on stdin before downloads over 1 GB; there is no terminal.
        ogb_pyg.decide_download = lambda url: True
        key = "ogbn-arxiv" if name == "arxiv_year" else "ogbn-products"
        dataset = PygNodePropPredDataset(key, root=str(graph_dir / "OGBN"))
        data = dataset[0]
        x, edge_index = data.x, data.edge_index
        if name == "arxiv_year":
            y = even_quantile_labels(data.node_year.view(-1).numpy(), 5)
            splits = random_splits(y, seeds)
        else:
            y = data.y.view(-1)
            idx = dataset.get_idx_split()
            splits = [(idx["train"], idx["valid"], idx["test"])] * seeds
    elif name in ("pokec", "snap_patents"):
        mat = linkx_mat(name.replace("_", "-"), graph_dir / "linkx")
        edge_index = torch.as_tensor(np.asarray(mat["edge_index"]), dtype=torch.long)
        feat = mat["node_feat"]
        feat = feat.toarray() if sp.issparse(feat) else np.asarray(feat)
        x = torch.as_tensor(feat, dtype=torch.float)
        if name == "pokec":
            y = torch.as_tensor(np.asarray(mat["label"]).reshape(-1), dtype=torch.long)
        else:
            y = even_quantile_labels(np.asarray(mat["years"]).reshape(-1), 5)
        splits = random_splits(y, seeds)
    else:
        raise ValueError(f"unknown dataset {name}")
    edges = canonical_edges(edge_index, x.size(0))
    return Graph(name, x.float(), y.view(-1).long(), edges, splits, metric)


def adjacency(edges: torch.Tensor, num_nodes: int) -> sp.csr_matrix:
    """Symmetric 0/1 CSR adjacency.

    Parameters
    ----------
    edges : torch.Tensor
        Canonical ``(2, m)`` edges.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    sp.csr_matrix
        Adjacency with sorted indices.
    """
    u, v = edges.numpy()
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.ones(rows.size, dtype=np.int8)
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    matrix.sort_indices()
    return matrix


def triangle_cuts(adj, edges, parts, sample, chunk=2048):
    """Count triangles on sampled edges and how many cross each partition.

    Every triangle has three edges, so uniform edge sampling weights every
    triangle equally: the crossing share is unbiased and the total is scaled
    by ``m / sample / 3``.

    Parameters
    ----------
    adj : sp.csr_matrix
        Symmetric adjacency.
    edges : torch.Tensor
        Canonical ``(2, m)`` edges.
    parts : list of np.ndarray
        Cluster of every node, one array per partition.
    sample : int
        Number of edges to sample (all edges if fewer).
    chunk : int, optional
        Edges per sparse product.

    Returns
    -------
    tuple
        Estimated triangle count, sampled edges, and the crossing share per
        partition.
    """
    u_all, v_all = edges.numpy()
    m = u_all.size
    if m > sample:
        pick = np.random.default_rng(0).choice(m, sample, replace=False)
        u_all, v_all = u_all[pick], v_all[pick]
    total, cut = 0, np.zeros(len(parts))
    for start in range(0, u_all.size, chunk):
        us, vs = u_all[start:start + chunk], v_all[start:start + chunk]
        common = adj[us].multiply(adj[vs]).tocoo()
        if common.nnz == 0:
            continue
        a, b, w = us[common.row], vs[common.row], common.col
        total += common.nnz
        for i, part in enumerate(parts):
            cut[i] += np.count_nonzero(
                (part[a] != part[b]) | (part[a] != part[w])
            )
    triangles = total * (m / u_all.size) / 3
    share = cut / total if total else np.full(len(parts), np.nan)
    return triangles, int(u_all.size), share


class Net(torch.nn.Module):
    """Two-layer MLP, GCN or GraphSAGE."""

    def __init__(self, kind, d_in, hidden, d_out):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.l1 = torch.nn.Linear(d_in, hidden)
            self.l2 = torch.nn.Linear(hidden, d_out)
        elif kind == "gcn":
            self.l1 = GCNConv(d_in, hidden, cached=True)
            self.l2 = GCNConv(hidden, d_out, cached=True)
        else:
            self.l1 = SAGEConv(d_in, hidden)
            self.l2 = SAGEConv(hidden, d_out)

    def forward(self, x, adj_t):
        """Return logits.

        Parameters
        ----------
        x : torch.Tensor
            Node features.
        adj_t : SparseTensor
            Transposed adjacency.

        Returns
        -------
        torch.Tensor
            Logits.
        """
        if self.kind == "mlp":
            h = F.relu(self.l1(x))
            return self.l2(F.dropout(h, 0.5, self.training))
        h = F.relu(self.l1(x, adj_t))
        return self.l2(F.dropout(h, 0.5, self.training), adj_t)


def score(logits, y, metric):
    """Accuracy, binary ROC-AUC or multilabel micro-F1.

    Parameters
    ----------
    logits : torch.Tensor
        Model outputs.
    y : torch.Tensor
        Targets.
    metric : str
        ``accuracy``, ``auroc`` or ``f1_micro``.

    Returns
    -------
    float
        Score.
    """
    if metric == "accuracy":
        return (logits.argmax(1) == y).float().mean().item()
    if metric == "f1_micro":
        pred = logits > 0
        tp = (pred & (y > 0.5)).sum().item()
        return 2 * tp / max(pred.sum().item() + (y > 0.5).sum().item(), 1)
    prob = logits.softmax(1)[:, 1].double()
    ranks = torch.empty_like(prob)
    ranks[torch.argsort(prob)] = torch.arange(
        1, prob.numel() + 1, dtype=prob.dtype, device=prob.device
    )
    pos = y == 1
    n_pos, n_neg = pos.sum().item(), (~pos).sum().item()
    if not n_pos or not n_neg:
        return float("nan")
    return ((ranks[pos].sum().item() - n_pos * (n_pos + 1) / 2)
            / (n_pos * n_neg))


def train(kind, g, x, adj_t, y, split, seed, args, device):
    """Full-batch training with early stopping on validation.

    Parameters
    ----------
    kind : str
        ``mlp``, ``gcn`` or ``sage``.
    g : Graph
        Dataset.
    x, y : torch.Tensor
        Features and targets on the device.
    adj_t : SparseTensor
        Transposed adjacency on the device.
    split : tuple
        Train, validation and test indices.
    seed : int
        Initialisation seed.
    args : argparse.Namespace
        Training settings.
    device : torch.device
        Device.

    Returns
    -------
    dict
        Best validation score, test score at that epoch, epochs and seconds.
    """
    torch.manual_seed(seed)
    out_dim = y.size(1) if g.multilabel else int(y.max()) + 1
    model = Net(kind, x.size(1), args.hidden, out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    train_idx, val_idx, test_idx = (s.to(device) for s in split)
    loss_fn = (
        F.binary_cross_entropy_with_logits if g.multilabel else F.cross_entropy
    )
    best_val, best_test, bad, start = -1.0, float("nan"), 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x, adj_t)[train_idx], y[train_idx])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, adj_t)
        val = score(logits[val_idx], y[val_idx], g.metric)
        if val > best_val:
            best_val, bad = val, 0
            best_test = score(logits[test_idx], y[test_idx], g.metric)
        else:
            bad += 1
            if bad >= args.patience:
                break
    return dict(val=best_val, test=best_test, epochs=epoch + 1,
                seconds=round(time.time() - start, 1))


def check(name: str, args) -> dict:
    """Run the screen for one dataset.

    Parameters
    ----------
    name : str
        Dataset name.
    args : argparse.Namespace
        Settings.

    Returns
    -------
    dict
        One result record.
    """
    start = time.time()
    g = load(name, args.data_dir, args.seeds)
    n, m = g.x.size(0), g.edges.size(1)
    u, v = g.edges
    record = dict(dataset=name, nodes=n, edges=m, features=g.x.size(1),
                  metric=g.metric, load_seconds=round(time.time() - start, 1))
    if not g.multilabel:
        both = (g.y[u] >= 0) & (g.y[v] >= 0)
        record["classes"] = int(g.y.max()) + 1
        record["edge_homophily"] = round(
            (g.y[u][both] == g.y[v][both]).float().mean().item(), 4
        )
    print(f"[{name}] loaded {n} nodes, {m} edges", flush=True)

    targets = []
    if name in CTNN_PARTS:
        targets.append(("ctnn", CTNN_PARTS[name]))
    targets += [(f"{s}_per_cluster", max(2, round(n / s))) for s in args.sizes]
    parts, partitions = [], []
    for label, k in targets:
        t0 = time.time()
        part = partition_nodes(g.edges, n, k).numpy()
        parts.append(part)
        partitions.append(dict(
            label=label, clusters=k, nodes_per_cluster=round(n / k, 1),
            edge_cut=round(float((part[u.numpy()] != part[v.numpy()]).mean()), 4),
            two_cluster_epoch_share=round((Q - 1) / (k - 1), 4),
            metis_seconds=round(time.time() - t0, 1),
        ))
        print(f"[{name}] {label}: K={k} edge cut "
              f"{partitions[-1]['edge_cut']}", flush=True)
    triangles, sampled, share = triangle_cuts(
        adjacency(g.edges, n), g.edges, parts, args.triangle_sample
    )
    record["triangles"] = int(round(triangles))
    record["triangle_sampled_edges"] = sampled
    for entry, s in zip(partitions, share):
        entry["triangle_cut"] = round(float(s), 4)
    record["partitions"] = partitions
    print(f"[{name}] triangles ~{record['triangles']}, cut "
          f"{[p['triangle_cut'] for p in partitions]}", flush=True)

    if not args.skip_train:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x, y = g.x.to(device), g.y.to(device)
        both = torch.cat([g.edges, g.edges.flip(0)], dim=1)
        adj_t = SparseTensor.from_edge_index(
            both, sparse_sizes=(n, n)
        ).t().to(device)
        models = {}
        for kind in ("mlp", "gcn", "sage"):
            runs = [train(kind, g, x, adj_t, y, split, seed, args, device)
                    for seed, split in enumerate(g.splits)]
            models[kind] = dict(
                test=round(float(np.mean([r["test"] for r in runs])), 4),
                test_std=round(float(np.std([r["test"] for r in runs])), 4),
                val=round(float(np.mean([r["val"] for r in runs])), 4),
                runs=runs,
            )
            print(f"[{name}] {kind}: test {models[kind]['test']}", flush=True)
        record["models"] = models
        record["structure_gain"] = round(
            max(models["gcn"]["test"], models["sage"]["test"])
            - models["mlp"]["test"], 4
        )
        del x, y, adj_t
        torch.cuda.empty_cache()
    record["seconds"] = round(time.time() - start, 1)
    return record


def main() -> None:
    """Screen every requested dataset, one JSON line each."""
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        try:
            record = check(name, args)
        except Exception as error:  # keep screening the other datasets
            traceback.print_exc()
            record = dict(dataset=name, error=f"{type(error).__name__}: {error}")
        with out.open("a") as handle:
            handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
