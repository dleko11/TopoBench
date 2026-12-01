"""Summarise a CUDA allocator snapshot by what the live memory is for.

Every live block is classified by the Python stack that allocated it:

* ``setup``: built before training (lifted cells, incidence matrices,
  exchange plans, encoder-first statistics) - standing structure;
* ``forward`` / ``backward``: allocated by a training or evaluation step -
  activations kept for backward plus the working set of the current
  operation;
* ``other``: anything else (data loading, the model's parameters, ...).

It then lists the largest allocation sites in this repository's code, so
the same summary works for any model and lifting.

    python scripts/distributed/memory_breakdown.py SNAPSHOT.pickle [...]
"""

from __future__ import annotations

import pickle
import sys
from collections import defaultdict

SETUP = ("make_runner", "build_local_plan", "build_shard", "EncoderFirst")
STEP = ("_forward", "forward", "__call__", "evaluate", "train")


def frames_of(block: dict) -> list[dict]:
    """Python frames of a block's allocation, innermost first.

    Parameters
    ----------
    block : dict
        Snapshot block.

    Returns
    -------
    list[dict]
        Frames with ``filename``, ``line`` and ``name``.
    """
    return [f for f in block.get("frames", []) if f["filename"].endswith(".py")]


def classify(frames: list[dict]) -> str:
    """Setup, forward, backward or other, from the allocating stack.

    Parameters
    ----------
    frames : list[dict]
        Python frames, innermost first.

    Returns
    -------
    str
        Category.
    """
    names = [f["name"] for f in frames]
    if any(n.startswith(SETUP) or n in SETUP for n in names):
        return "setup"
    if any("backward" in n for n in names):
        return "backward"
    if any(n.endswith(STEP) or n in STEP for n in names):
        return "forward"
    return "other"


def site(frames: list[dict]) -> str:
    """Innermost frame in this repository's code.

    Parameters
    ----------
    frames : list[dict]
        Python frames, innermost first.

    Returns
    -------
    str
        ``file:line function``, or ``?`` when no repository frame exists.
    """
    for frame in frames:
        path = frame["filename"]
        for root in ("topobench/", "scripts/"):
            if root in path:
                short = path[path.index(root):]
                return f"{short}:{frame['line']} {frame['name']}"
    return "?"


def summarise(path: str, top: int = 20) -> None:
    """Print the breakdown of one snapshot.

    Parameters
    ----------
    path : str
        Snapshot file.
    top : int, optional
        Number of allocation sites to list.
    """
    with open(path, "rb") as handle:
        snapshot = pickle.load(handle)
    by_kind, by_site = defaultdict(int), defaultdict(int)
    reserved = 0
    for segment in snapshot["segments"]:
        reserved += segment["total_size"]
        for block in segment["blocks"]:
            if block["state"] != "active_allocated":
                continue
            frames = frames_of(block)
            kind = classify(frames)
            by_kind[kind] += block["size"]
            by_site[(kind, site(frames))] += block["size"]
    gib = 1024**3
    total = sum(by_kind.values())
    print(f"== {path}: {total / gib:.2f} GiB allocated, "
          f"{reserved / gib:.2f} GiB reserved")
    for kind, size in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        print(f"  {kind:9s} {size / gib:8.2f} GiB")
    print("  largest sites:")
    for (kind, where), size in sorted(by_site.items(), key=lambda kv: -kv[1])[:top]:
        print(f"    {size / gib:7.2f} GiB  {kind:9s} {where}")


if __name__ == "__main__":
    for snapshot_path in sys.argv[1:]:
        summarise(snapshot_path)
