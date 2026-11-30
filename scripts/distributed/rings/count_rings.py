"""Count chordless cycles (rings) up to length K on the paper's datasets.

Exports the canonical undirected edge list, builds ``count_rings.cpp`` if
needed and runs it. Also cross-checks the C++ counter against a brute-force
Python enumeration on small random graphs.

    python scripts/distributed/rings/count_rings.py --dataset coauthor_physics --k 5
    python scripts/distributed/rings/count_rings.py --selftest
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BINARY = HERE / "count_rings"


def build() -> Path:
    """Compile the counter if the binary is missing or stale.

    Returns
    -------
    Path
        Path of the compiled binary.
    """
    source = HERE / "count_rings.cpp"
    if not BINARY.exists() or BINARY.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-pthread",
                str(source),
                "-o",
                str(BINARY),
            ],
            check=True,
        )
    return BINARY


def write_edges(edges: torch.Tensor, num_nodes: int, path: Path) -> None:
    """Write ``n, m`` and the (u, v) pairs as int64."""
    pairs = edges.t().contiguous().numpy().astype(np.int64)
    with open(path, "wb") as handle:
        np.array([num_nodes, pairs.shape[0]], dtype=np.int64).tofile(handle)
        pairs.tofile(handle)


def count(edges: torch.Tensor, num_nodes: int, k: int, threads=None) -> dict:
    """Count rings of length 3..k (edges: canonical, each pair once).

    Returns
    -------
    dict
        Counts per length and timings from the C++ counter.
    """
    binary = build()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "edges.bin"
        write_edges(edges, num_nodes, path)
        command = [str(binary), str(path), str(k)]
        if threads:
            command.append(str(threads))
        out = subprocess.run(
            command, check=True, capture_output=True, text=True
        )
    return json.loads(out.stdout)


def brute_force(edges: torch.Tensor, num_nodes: int, k: int) -> dict:
    """Rings of length 3..k by checking every vertex subset (tiny graphs).

    Returns
    -------
    dict
        Counts per length.
    """
    adjacent = set(map(tuple, edges.t().tolist()))
    adjacent |= {(b, a) for a, b in adjacent}
    counts = {}
    for length in range(3, k + 1):
        total = 0
        for subset in itertools.combinations(range(num_nodes), length):
            inside = [
                (a, b)
                for a, b in itertools.combinations(subset, 2)
                if (a, b) in adjacent
            ]
            if len(inside) != length:
                continue  # an induced cycle has exactly `length` edges
            degree = {v: 0 for v in subset}
            for a, b in inside:
                degree[a] += 1
                degree[b] += 1
            if any(d != 2 for d in degree.values()):
                continue
            # 2-regular with `length` vertices: one cycle iff connected
            seen, stack = {subset[0]}, [subset[0]]
            while stack:
                u = stack.pop()
                for a, b in inside:
                    for x, y in ((a, b), (b, a)):
                        if x == u and y not in seen:
                            seen.add(y)
                            stack.append(y)
            total += len(seen) == length
        counts[f"rings_{length}"] = total
    return counts


def selftest(trials: int = 30, k: int = 6) -> None:
    """Compare the C++ counter with brute force on random graphs."""
    generator = torch.Generator().manual_seed(0)
    for trial in range(trials):
        n = int(torch.randint(5, 13, (1,), generator=generator))
        p = float(torch.rand(1, generator=generator)) * 0.6 + 0.15
        pairs = torch.combinations(torch.arange(n), 2)
        keep = torch.rand(pairs.size(0), generator=generator) < p
        edges = pairs[keep].t()
        fast = count(edges, n, k, threads=2)
        slow = brute_force(edges, n, k)
        for key, value in slow.items():
            assert fast[key] == value, (trial, key, fast[key], value)
    print(
        f"selftest: C++ counter matches brute force on {trials} random graphs (K={k})"
    )


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-dir", default="datasets")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument(
        "--cliques",
        type=int,
        default=0,
        help="Count cliques of this size instead of rings (4 = tetrahedra).",
    )
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    sys.path.insert(0, str(HERE.parent))
    from train_scn import load_dataset

    x, edge_index, _, _ = load_dataset(args.dataset, args.data_dir, 0)
    edges = edge_index[:, edge_index[0] < edge_index[1]]
    if args.cliques:
        import time

        sys.path.insert(0, str(HERE.parents[2]))
        from topobench.distributed.rings import count_cliques

        start = time.perf_counter()
        total = count_cliques(edges, x.size(0), args.cliques, args.threads)
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    f"cliques_{args.cliques}": total,
                    "count_seconds": time.perf_counter() - start,
                }
            )
        )
        return
    result = count(edges, x.size(0), args.k, args.threads)
    result["dataset"] = args.dataset
    print(json.dumps(result))


if __name__ == "__main__":
    main()
