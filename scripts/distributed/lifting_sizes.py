"""Count the cells of heavier liftings without listing them.

For each dataset: cliques of 3, 4 and 5 vertices (triangles, tetrahedra,
4-simplices), chordless rings of length 3..K, and the incidences of the
1-hop and 2-hop neighbourhood hypergraphs (one hyperedge per vertex,
containing every vertex within that distance). Each count is appended to
``--out`` as soon as it finishes, so a count that runs too long does not
lose the others.

    python scripts/distributed/lifting_sizes.py --datasets arxiv_year \
        --data-dir datasets --out logs/distributed/lifting_sizes.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "distributed"))

from dataset_check import adjacency, load  # noqa: E402

from topobench.distributed.rings import owned_counts  # noqa: E402


def two_hop_incidences(adj: sp.csr_matrix, chunk: int = 20_000) -> int:
    """Sum over vertices of the vertices within two hops (itself included).

    Parameters
    ----------
    adj : sp.csr_matrix
        Symmetric adjacency.
    chunk : int, optional
        Rows per sparse product.

    Returns
    -------
    int
        Number of nonzeros of ``(A + I)^2``.
    """
    n = adj.shape[0]
    one = (adj + sp.identity(n, format="csr", dtype=adj.dtype)).astype(np.int32)
    total = 0
    for start in range(0, n, chunk):
        total += (one[start:start + chunk] @ one).nnz
    return int(total)


def main() -> None:
    """Count every requested lifting for every requested dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="datasets")
    parser.add_argument("--out", default="logs/distributed/lifting_sizes.jsonl")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--max-ring", type=int, default=5)
    parser.add_argument("--max-clique", type=int, default=5)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(record: dict) -> None:
        print(record, flush=True)
        with out.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    for name in args.datasets:
        g = load(name, args.data_dir, 1)
        n, edges = g.x.size(0), g.edges
        degree = np.bincount(edges.numpy().ravel(), minlength=n)
        emit(dict(dataset=name, nodes=n, edges=edges.size(1),
                  max_degree=int(degree.max()),
                  sum_degree_squared=int((degree.astype(np.int64) ** 2).sum())))
        adj = adjacency(edges, n)
        start = time.time()
        emit(dict(dataset=name, lifting="hypergraph_1hop",
                  incidences=int(adj.nnz + n),
                  seconds=round(time.time() - start, 1)))
        start = time.time()
        emit(dict(dataset=name, lifting="hypergraph_2hop",
                  incidences=two_hop_incidences(adj),
                  seconds=round(time.time() - start, 1)))
        for size in range(3, args.max_clique + 1):
            start = time.time()
            try:
                count = int(owned_counts(edges, n, "cliques", size,
                                         threads=args.threads).sum())
            except Exception as error:  # e.g. a size the kernel lacks
                emit(dict(dataset=name, lifting=f"cliques_{size}",
                          error=f"{type(error).__name__}: {error}"))
                continue
            emit(dict(dataset=name, lifting=f"cliques_{size}", cells=count,
                      seconds=round(time.time() - start, 1)))
        previous = None
        for length in range(4, args.max_ring + 1):
            start = time.time()
            total = int(owned_counts(edges, n, "rings", length,
                                     threads=args.threads).sum())
            record = dict(dataset=name, lifting=f"rings_le_{length}",
                          cells=total, seconds=round(time.time() - start, 1))
            if previous is not None:
                record[f"rings_{length}"] = total - previous
            previous = total
            emit(record)


if __name__ == "__main__":
    main()
