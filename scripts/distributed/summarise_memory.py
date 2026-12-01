"""One line per run of ``train_scn.py`` reports: memory, time, losses.

    python scripts/distributed/summarise_memory.py OUT_DIR

For each ``OUT_DIR/<run>/*.json``: the busiest process's peak allocated GPU
memory over training and checks, rank 0's training-step and check peaks,
the most any process held on its GPU (``device_used``), the structure
parked in host memory, bytes offloaded per step, mean epoch seconds
(first epoch excluded), the swap time per check, and the step losses.
"""

from __future__ import annotations

import glob
import json
import sys

GB = 1e9


def summarise(path: str) -> str:
    """Summary line of one report.

    Parameters
    ----------
    path : str
        Report file.

    Returns
    -------
    str
        One line.
    """
    name = path.split("/")[-2]
    report = json.load(open(path))
    if report.get("oom") or "history" not in report:
        return f"{name:24s} out of memory ({report.get('oom_phase')})"
    history, checks = report["history"], report["checks"]
    processes = report["processes"]
    peak = max(p["train_peak_gpu_bytes"] for p in processes) / GB
    step = max(h["step_peak_bytes"] for h in history) / GB
    check = max((c["eval_peak_bytes"] for c in checks), default=0) / GB
    used = max(
        [h.get("device_used_bytes", 0) for h in history]
        + [c.get("device_used_bytes", 0) for c in checks]
    ) / GB
    parked = max(
        sum(p.get("parked_bytes", {}).values()) for p in processes
    ) / GB
    moved = max(h["offloaded_bytes"] for h in history) / GB
    swap = max((c.get("swap_seconds", 0) for c in checks), default=0)
    evals = max((c["eval_seconds"] for c in checks), default=0)
    losses = [round(h["loss"], 6) for h in history]
    return (
        f"{name:24s} peak {peak:5.1f} | step {step:5.1f} | check "
        f"{check:5.1f} | GPU used {used:5.1f} | parked {parked:4.1f} | "
        f"offload {moved:4.1f}/step | epoch {report['mean_epoch_seconds']:7.3f}"
        f" s | eval {evals:6.2f} s (swap {swap:4.2f}) | losses {losses}"
    )


if __name__ == "__main__":
    print("GB: peak allocated (busiest process), rank-0 step and check "
          "peaks, most held on a GPU, parked structure")
    for report_path in sorted(glob.glob(f"{sys.argv[1]}/*/*.json")):
        if "/check_" in report_path:
            continue
        print(summarise(report_path))
