#!/usr/bin/env bash
# Activation offload check, meant for 6 x A100-40GB.
#
# 1. Exactness: Coauthor Physics CWN (rings <= 4) for 3 epochs with and
#    without --offload-activations; the step losses must agree.
# 2. Memory and time: Yelp CWN (rings <= 3) and SCN, 4 epochs with a
#    full-graph check every 2, with and without offload. Each report records
#    the peak of every training step and every check separately, and the
#    bytes moved to the host per step.
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_offload_check.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
OUT="${OUT:-logs/distributed/offload_check}"
mkdir -p "$OUT/logs"

run() {  # name ARGS...
    local name="$1"
    shift
    "$TORCHRUN" --nproc_per_node "$NPROC" --master_port 29770 \
        scripts/distributed/train_scn.py --mode dist --encoder-first \
        --data-dir "$DATA_DIR" --out "$OUT/$name" "$@" \
        > "$OUT/logs/$name.log" 2>&1
    echo "$(date +%T) $name exit $?" >> "$OUT/progress.out"
}

physics=(--dataset coauthor_physics --model cwn --ring-length 4 --hidden 32
         --lr 0.01 --weight-decay 0 --proj-dropout 0.2 --lr-step 0 --seed 42
         --max-epochs 3 --val-every 3 --patience 5)
run physics_cwn_plain "${physics[@]}"
run physics_cwn_offload "${physics[@]}" --offload-activations

yelp=(--dataset yelp --hidden 128 --lr-step 0 --seed 42 --max-epochs 4
      --val-every 2 --patience 5)
cwn=(--model cwn --ring-length 3 --lr 0.003 --weight-decay 0.0001
     --proj-dropout 0)
scn=(--model scn --lr 0.01 --weight-decay 0 --proj-dropout 0.5)
run yelp_cwn_plain "${yelp[@]}" "${cwn[@]}"
run yelp_cwn_offload "${yelp[@]}" "${cwn[@]}" --offload-activations
run yelp_scn_plain "${yelp[@]}" "${scn[@]}"
run yelp_scn_offload "${yelp[@]}" "${scn[@]}" --offload-activations

"$PY" - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import glob, json, sys
gb = 1e9
for path in sorted(glob.glob(f"{sys.argv[1]}/*/*.json")):
    name = path.split("/")[-2]
    r = json.load(open(path))
    if r.get("oom") or "history" not in r:
        print(f"{name:22s} out of memory ({r.get('oom_phase')})")
        continue
    steps = [h["step_peak_bytes"] / gb for h in r["history"]]
    checks = [c["eval_peak_bytes"] / gb for c in r["checks"]]
    moved = max(h["offloaded_bytes"] for h in r["history"]) / gb
    peak = max(p["train_peak_gpu_bytes"] for p in r["processes"]) / gb
    print(f"{name:22s} peak {peak:5.1f} GB | step peak (rank 0) "
          f"{max(steps):5.1f} GB | check peak {max(checks, default=0):5.1f} GB"
          f" | to host {moved:5.1f} GB/step | epoch "
          f"{r['mean_epoch_seconds']:.3f} s | losses "
          f"{[round(h['loss'], 7) for h in r['history']]}")
EOF
cat "$OUT/progress.out"
touch "$OUT/DONE"
