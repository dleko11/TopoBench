#!/usr/bin/env bash
# Exact full-batch SCN, SCCNN (clique complex up to triangles), CWN on rings
# up to length 3 ("cwn") and CWN on TopoBench's cycle basis ("cwn_cycles",
# Cluster-TNN's CellCycleLiftingSelective, cycles up to length 9) on
# tolokers, on 6 A100s, everything encoder-first, logged to wandb
# (topobench-scalability / partition-before-lift).
#
# Cluster-TNN's tolokers runs (tolokers_partitioning) use TopoBench's untuned
# defaults for every model (lr 1e-3, weight decay 0, width 128, projection
# dropout 0), at most 1,500 epochs with patience 130, and split fold 0 for
# all of their seeds. Its full-graph SCN and SCCNN runs (tolokers_full) all
# crashed. We keep its width, regularisation, epoch cap and patience, use a
# constant lr (one step per epoch makes StepLR(50) stop training early), and
# stay on fold 0.
#
# DROP=P (ablation): remove every edge between the parts of a METIS
# partition into P parts (Cluster-TNN's partitioner; P=2048 gives its
# clusters), and with it every cell spanning parts, and train full batch.
#
# 0. Optional (CHECK="model ..."): float64 equivalence check of NPROC
#    processes against the full graph on rank 0, for 5 training steps.
# 1. Probe: each model for 2 epochs with a check every epoch, on NPROC GPUs
#    and on one GPU (does the whole graph fit?). A model whose NPROC probe
#    fails is skipped.
# 2. Per model: lr {1e-3, 3e-3, 1e-2} (constant, seed 42), then the best lr
#    for 5 model seeds, all on fold 0.
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_tolokers.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
MODELS="${MODELS:-scn sccnn}"
CHECK="${CHECK:-}"
DROP="${DROP:-}"
OUT="${OUT:-logs/distributed/tolokers}"
PROJECT="${WANDB_PROJECT:-partition-before-lift}"
ENTITY="${WANDB_ENTITY:-topobench-scalability}"
mkdir -p "$OUT/logs"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$OUT/.wandb_config}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/.wandb_cache}"
log() { echo "$(date +%T) $*" >> "$OUT/progress.out"; }

# Clique complex up to triangles; CWN on chordless rings up to length 3 (the
# same triangles), or on Cluster-TNN's cycle basis (cycles up to length 9),
# which rank 0 lifts once for the whole graph before it is partitioned.
model_flags() {
    case "$1" in
        cwn) echo "--model cwn --ring-length 3" ;;
        cwn_cycles) echo "--model cwn --cwn-cells cycles --max-cycle-length 9" ;;
        *) echo "--model $1 --complex-dim 2" ;;
    esac
}

label() { echo "$1${DROP:+_drop$DROP}"; }  # model name in runs and groups

# ours MODEL GROUP NAME NPROC ARGS... (empty GROUP: no wandb)
ours() {
    local model="$1" group="$2" name="$3" nproc="$4"
    shift 4
    local wandb=()
    if [[ -n "$group" ]]; then
        wandb=(--wandb-project "$PROJECT" --wandb-entity "$ENTITY"
               --wandb-group "$group" --wandb-name "$name")
    fi
    local gpus
    gpus=$(seq -s, 0 $((nproc - 1)))
    # shellcheck disable=SC2046
    CUDA_VISIBLE_DEVICES="$gpus" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$TORCHRUN" --nproc_per_node "$nproc" --master_port 29740 \
        scripts/distributed/train_scn.py --mode "${MODE:-dist}" \
        --encoder-first $(model_flags "$model") \
        ${DROP:+--drop-crossing "$DROP"} \
        --dataset tolokers --data-seed 0 \
        --data-dir "$DATA_DIR" --hidden 128 --weight-decay 0 \
        --proj-dropout 0 --lr-step 0 --out "$OUT/${group:-probe}/$name" \
        ${wandb[@]+"${wandb[@]}"} "$@" > "$OUT/logs/$name.log" 2>&1
    local status=$?
    log "$name exit $status"
    return $status
}

best_lr() {  # grid folder -> lr of the best validation run (empty if none)
    "$PY" - "$1" <<'EOF'
import glob, json, sys
runs = [json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/*/*.json")]
runs = [r for r in runs if r.get("best", {}).get("val") is not None]
if runs:
    print(max(runs, key=lambda r: r["best"]["val"])["args"]["lr"])
EOF
}

# --- 0. Equivalence check ------------------------------------------------------
for model in $CHECK; do
    MODE=check ours "$model" "" "tolokers_$(label "$model")_check_P${NPROC}" "$NPROC" \
        --lr 0.001 --seed 42 --check-steps 5
done

# --- 1. Probe -----------------------------------------------------------------
check=(--lr 0.001 --seed 42 --max-epochs 2 --val-every 1 --patience 5)
FITS=""
for model in $MODELS; do
    if ours "$model" "" "tolokers_$(label "$model")_probe_P${NPROC}" "$NPROC" \
        "${check[@]}"; then
        FITS="$FITS $model"
    fi
    ours "$model" "" "tolokers_$(label "$model")_probe_P1" 1 "${check[@]}"
done
log "fits on $NPROC GPUs:$FITS"

# --- 2. Exact runs ----------------------------------------------------------------
protocol=(--max-epochs 1500 --val-every 10 --patience 13)
for model in $FITS; do
    for lr in 0.001 0.003 0.01; do
        ours "$model" "tolokers-$(label "$model")-grid" \
            "tolokers_$(label "$model")_lr${lr}" \
            "$NPROC" "${protocol[@]}" --lr "$lr" --seed 42
    done
    best=$(best_lr "$OUT/tolokers-$(label "$model")-grid")
    log "$(label "$model") best grid lr ${best:-none}"
    [[ -z "$best" ]] && continue
    for i in 0 1 2 3 4; do
        ours "$model" "tolokers-$(label "$model")-dist" \
            "tolokers_$(label "$model")_dist_seed$i" "$NPROC" "${protocol[@]}" \
            --lr "$best" --seed "$((42 + i))"
    done
done
touch "$OUT/DONE"
