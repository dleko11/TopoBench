#!/usr/bin/env bash
# CWN (rings up to length 3) and SCCNN (clique complex with tetrahedra) on
# Yelp (inductive), on 6 A100s (SCCNN fits 40 GB since 8ce59e5), everything
# encoder-first.
# Final runs and searches are logged to wandb (topobench-scalability /
# partition-before-lift).
#
# 1. Probe: each model for 2 epochs with a full-graph check every epoch, so
#    the training and evaluation peaks are both reached; CWN also on one GPU
#    (does the whole graph fit?). A model whose probe fails is skipped.
# 2. Per model: lr {1e-3, 3e-3, 1e-2} (constant, seed 42), then the best lr
#    for 5 seeds. Weight decay, width and projection dropout are the
#    Cluster-TNN Optuna values.
# 3. Cluster-TNN (CTNN_MODELS) on the same liftings, encoder-first, with test (batched
#    and 10-pass ensemble): seed 0 of each model first (builds its
#    cluster cache), then seeds 1-4, one run per GPU.
#
# PROBE=0 skips step 1 (every model in MODELS is taken to fit), and
# CTNN_MODELS="" skips step 3.
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_yelp_cwn_sccnn.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
PROBE="${PROBE:-1}"
MODELS="${MODELS:-cwn sccnn}"
# Cluster-TNN reruns only where an exact run exists (SCCNN with tetrahedra
# does not fit 6 x A100-80GB).
CTNN_MODELS="${CTNN_MODELS-cwn}"
OUT="${OUT:-logs/distributed/yelp_cwn_sccnn}"
PROJECT="${WANDB_PROJECT:-partition-before-lift}"
ENTITY="${WANDB_ENTITY:-topobench-scalability}"
mkdir -p "$OUT/logs"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$OUT/.wandb_config}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/.wandb_cache}"
log() { echo "$(date +%T) $*" >> "$OUT/progress.out"; }

# Cluster-TNN's Yelp Optuna values (optuna_inductive_partitioning_yelp_split_
# fixed_inductive): "lr weight_decay hidden proj_dropout".
hparams() {
    case "$1" in
        sccnn) echo "0.001 0 128 0.2" ;;
        cwn) echo "0.001 0.0001 128 0" ;;
    esac
}

lifting_flags() {
    case "$1" in
        sccnn) echo "--complex-dim 3" ;;
        cwn) echo "--ring-length 3" ;;
    esac
}

# ours MODEL GROUP NAME NPROC ARGS... (empty GROUP: no wandb)
ours() {
    local model="$1" group="$2" name="$3" nproc="$4" lr wd hidden pd
    shift 4
    read -r lr wd hidden pd <<< "$(hparams "$model")"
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
        scripts/distributed/train_scn.py --mode dist --encoder-first \
        --model "$model" $(lifting_flags "$model") --dataset yelp \
        --data-dir "$DATA_DIR" --hidden "$hidden" --weight-decay "$wd" \
        --proj-dropout "$pd" --lr-step 0 --out "$OUT/${group:-probe}/$name" \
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

# --- 1. Probe -----------------------------------------------------------------
check=(--lr 0.001 --seed 42 --max-epochs 2 --val-every 1 --patience 5)
FITS=""
if [[ "$PROBE" == 1 ]]; then
    for model in $MODELS; do
        if ours "$model" "" "yelp_${model}_probe_P${NPROC}" "$NPROC" \
            "${check[@]}"; then
            FITS="$FITS $model"
        fi
    done
    ours cwn "" yelp_cwn_probe_P1 1 "${check[@]}"
else
    FITS="$MODELS"
fi
log "fits on $NPROC GPUs:$FITS"

# --- 2. Our exact runs ----------------------------------------------------------
yelp=(--max-epochs 1000 --val-every 20 --patience 6)
for model in $FITS; do
    for lr in 0.001 0.003 0.01; do
        ours "$model" "yelp-${model}-grid" "yelp_${model}_lr${lr}" "$NPROC" \
            "${yelp[@]}" --lr "$lr" --seed 42
    done
    best=$(best_lr "$OUT/yelp-${model}-grid")
    log "$model best grid lr ${best:-none}"
    [[ -z "$best" ]] && continue
    for i in 0 1 2 3 4; do
        ours "$model" "yelp-${model}-dist" "yelp_${model}_dist_seed$i" \
            "$NPROC" "${yelp[@]}" --lr "$best" --seed "$((42 + i))" \
            --data-seed "$i"
    done
done

# --- 3. Cluster-TNN -------------------------------------------------------------
ctnn() {  # model seed gpu
    local model="$1" seed="$2" gpu="$3" lr wd hidden pd
    read -r lr wd hidden pd <<< "$(hparams "$model")"
    local name="yelp_${model}_ctnn_seed${seed}" lifting=()
    if [[ "$model" == "cwn" ]]; then
        lifting=(
            model=cell/cwn transforms=liftings/graph2cell_default
            "transforms/liftings/graph2cell@transforms.graph2cell_lifting=rings"
            transforms.graph2cell_lifting.max_cell_length=3
            transforms.graph2cell_lifting.feature_lifting=null
        )
    else
        lifting=(
            model=simplicial/sccnn_custom
            transforms=liftings/graph2simplicial_default
            "transforms/liftings/graph2simplicial@transforms.graph2simplicial_lifting=clique_selective"
            transforms.graph2simplicial_lifting.complex_dim=3
            transforms.graph2simplicial_lifting.feature_lifting=null
        )
    fi
    local start end
    start=$(date +%s.%N)
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m topobench \
        dataset=graph/yelp_for_partitioning "${lifting[@]}" \
        +model.feature_encoder.encoder_first=true \
        trainer=gpu "trainer.devices=[0]" \
        optimizer.parameters.lr="$lr" optimizer.parameters.weight_decay="$wd" \
        model.feature_encoder.out_channels="$hidden" \
        model.feature_encoder.proj_dropout="$pd" \
        dataset.dataloader_params.batch_size=1 \
        dataset.dataloader_params.num_workers=1 \
        dataset.split_params.split_type=fixed \
        dataset.split_params.learning_setting=inductive seed="$seed" \
        dataset.loader.parameters.stream.q=20 \
        ++dataset.loader.parameters.stream.q_val=20 \
        ++dataset.loader.parameters.stream.q_test=20 \
        dataset.loader.parameters.cluster.num_parts=7000 \
        trainer.max_epochs=300 trainer.min_epochs=1 \
        trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=5 \
        "test_inference.protocols=[batched,ensemble]" +trainer.enable_progress_bar=false \
        extras.enforce_tags=false \
        paths.data_dir="$DATA_DIR" \
        logger=wandb logger.wandb.project="$PROJECT" \
        +logger.wandb.entity="$ENTITY" \
        logger.wandb.group="yelp-${model}-ctnn" \
        +logger.wandb.name="$name" \
        hydra.run.dir="$OUT/ctnn/runs/$name" > "$OUT/logs/$name.log" 2>&1
    local status=$?
    end=$(date +%s.%N)
    echo "$name status=$status start=$start end=$end" >> "$OUT/ctnn_wall.txt"
    log "$name exit $status"
}

gpu=0
for model in $CTNN_MODELS; do  # seed 0 of each model, one GPU each
    ctnn "$model" 0 "$gpu" &
    gpu=$((gpu + 1))
done
wait
queue=()
for model in $CTNN_MODELS; do
    for seed in 1 2 3 4; do queue+=("$model $seed"); done
done
for gpu in $(seq 0 $((NPROC - 1))); do
    (
        for ((j = gpu; j < ${#queue[@]}; j += NPROC)); do
            read -r model seed <<< "${queue[$j]}"
            ctnn "$model" "$seed" "$gpu"
        done
    ) &
done
wait
touch "$OUT/DONE"
