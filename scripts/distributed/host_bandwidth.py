"""Host-GPU copy bandwidth with every GPU of the node copying at once.

The ceiling for activation offload and host parking. One process per GPU:

    torchrun --nproc_per_node 6 scripts/distributed/host_bandwidth.py --gb 4

Each process times device-to-host and host-to-device copies of a pinned
buffer, alone (one process at a time) and with all processes at once, and
the time to page-lock the buffer with PyTorch's pinned allocator and with
``pinned_empty``.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from topobench.distributed.pinned import bind_to_gpu, pinned_empty


def timed_copies(device_tensor, host, repeats: int) -> tuple[float, float]:
    """Seconds per device-to-host and host-to-device copy.

    Returns
    -------
    tuple[float, float]
        Mean seconds of each direction.
    """
    out = []
    for source, target in ((device_tensor, host), (host, device_tensor)):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            target.copy_(source, non_blocking=True)
        torch.cuda.synchronize()
        out.append((time.perf_counter() - start) / repeats)
    return tuple(out)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gb", type=float, default=4.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--bind",
        action="store_true",
        help="Run each process on its GPU's NUMA-local CPUs first.",
    )
    parser.add_argument(
        "--local-memory",
        action="store_true",
        help="Place the pinned buffer on the GPU's NUMA node (mbind).",
    )
    args = parser.parse_args()
    dist.init_process_group("nccl")
    me, world = dist.get_rank(), dist.get_world_size()
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    torch.cuda.set_device(device)
    cpus = bind_to_gpu(device) if args.bind else []
    numel = int(args.gb * 2**30 / 4)
    gb = numel * 4 / 1e9

    start = time.perf_counter()
    rounded = torch.empty(numel, dtype=torch.float32, pin_memory=True)
    torch_pin = time.perf_counter() - start
    del rounded
    start = time.perf_counter()
    host = pinned_empty(
        (numel,), torch.float32, device if args.local_memory else None
    )
    exact_pin = time.perf_counter() - start
    host.fill_(1.0)
    device_tensor = torch.ones(numel, device=device)

    rows = {}
    for turn in range(world):  # one process at a time
        dist.barrier()
        if turn == me:
            rows["alone"] = timed_copies(device_tensor, host, args.repeats)
        dist.barrier()
    dist.barrier()
    rows["together"] = timed_copies(device_tensor, host, args.repeats)
    dist.barrier()
    line = (
        f"rank {me}{' cpus ' + str(cpus[:2]) if cpus else ''}: {gb:.1f} GB | pin (torch) {torch_pin:.2f} s, "
        f"pin (exact) {exact_pin:.2f} s | "
        + " | ".join(
            f"{name}: to host {gb / d2h:.1f} GB/s, to GPU {gb / h2d:.1f} GB/s"
            for name, (d2h, h2d) in rows.items()
        )
    )
    lines = [None] * world
    dist.all_gather_object(lines, line)
    if me == 0:
        print("\n".join(lines), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
