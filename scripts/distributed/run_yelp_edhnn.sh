#!/usr/bin/env bash
# EDHNN on Yelp (one-hop neighbourhood hypergraph, inductive), all arms,
# plus a small EDHNN protocol check on Coauthor Physics. Everything is
# logged to wandb (topobench-scalability / partition-before-lift).
#
# Block A (all NPROC GPUs):
#   physics-edhnn-protocol : lr {1e-2, 3e-3} x StepLR {50, constant}, seed 0
#   yelp-edhnn-grid        : lr {1e-3, 3e-3, 1e-2}, constant, seed 42
#   yelp-edhnn-dist        : best grid lr, 5 seeds
# Block B (one lane per GPU, in parallel, best lr):
#   GPU 0 yelp-edhnn-full  : whole graph, TopoBench modules, 5 seeds
#   GPU 1 yelp-edhnn-p1    : our code on one GPU, 5 seeds
#   GPU 2-5 yelp-edhnn-ctnn: Cluster-TNN (Optuna settings), validation only;
#                            seed 0 first (builds the cluster cache)
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_yelp_edhnn.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
OUT="${OUT:-logs/distributed/yelp_edhnn}"
PROJECT="${WANDB_PROJECT:-partition-before-lift}"
ENTITY="${WANDB_ENTITY:-topobench-scalability}"
mkdir -p "$OUT/logs"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$OUT/.wandb_config}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/.wandb_cache}"
log() { echo "$(date +%T) $*" >> "$OUT/progress.out"; }

# ours GROUP NAME MODE NPROC|GPU ARGS... (NPROC for dist, GPU id otherwise)
ours() {
    local group="$1" name="$2" mode="$3" where="$4"
    shift 4
    local common=(
        scripts/distributed/train_scn.py --model edhnn --encoder-first
        --out "$OUT/$group/$name" --wandb-project "$PROJECT"
        --wandb-entity "$ENTITY" --wandb-group "$group" --wandb-name "$name"
        "$@"
    )
    if [[ "$mode" == "dist" ]]; then
        "$TORCHRUN" --nproc_per_node "$where" --master_port 29730 \
            "${common[@]}" --mode dist > "$OUT/logs/$name.log" 2>&1
    elif [[ "$mode" == "p1" ]]; then
        CUDA_VISIBLE_DEVICES="$where" "$TORCHRUN" --nproc_per_node 1 \
            --master_port 29731 "${common[@]}" --mode dist \
            > "$OUT/logs/$name.log" 2>&1
    else
        CUDA_VISIBLE_DEVICES="$where" "$PY" "${common[@]}" --mode full \
            > "$OUT/logs/$name.log" 2>&1
    fi
    log "$name exit $?"
}

yelp=(--dataset yelp --data-dir "$DATA_DIR" --hidden 128 --proj-dropout 0
      --dropout 0.5 --weight-decay 0 --lr-step 0 --max-epochs 1000
      --val-every 20 --patience 6)

# --- Block A ---------------------------------------------------------------
for lr in 0.01 0.003; do
    for step in 50 0; do
        ours physics-edhnn-protocol "physics_edhnn_lr${lr}_step${step}" dist \
            "$NPROC" --dataset coauthor_physics --data-dir "$DATA_DIR" \
            --data-seed 0 --seed 42 --hidden 128 --proj-dropout 0.2 \
            --dropout 0.5 --weight-decay 0 --lr "$lr" --lr-step "$step" \
            --max-epochs 600
    done
done
for lr in 0.001 0.003 0.01; do
    ours yelp-edhnn-grid "yelp_edhnn_lr${lr}" dist "$NPROC" "${yelp[@]}" \
        --lr "$lr" --seed 42
done
BEST=$("$PY" - "$OUT/yelp-edhnn-grid" <<'EOF'
import glob, json, sys
best = max(
    (json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/*/*.json")),
    key=lambda d: d.get("best", {}).get("val", -1),
)
print(best["args"]["lr"])
EOF
)
log "best grid lr $BEST"
for i in 0 1 2 3 4; do
    ours yelp-edhnn-dist "yelp_edhnn_dist_seed$i" dist "$NPROC" "${yelp[@]}" \
        --lr "$BEST" --seed "$((42 + i))" --data-seed "$i"
done

# --- Block B ---------------------------------------------------------------
ctnn() {  # seed gpu
    local seed="$1" gpu="$2" name="yelp_edhnn_ctnn_seed$1"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m topobench \
        dataset=graph/yelp_for_partitioning model=hypergraph/edgnn \
        transforms=liftings/graph2hypergraph_default \
        "transforms/liftings/graph2hypergraph@transforms.graph2hypergraph_lifting=khop_large_scale" \
        transforms.graph2hypergraph_lifting.feature_lifting=null \
        "+model.feature_encoder.selected_dimensions=[0]" \
        trainer=gpu "trainer.devices=[0]" \
        optimizer.parameters.lr=0.0001 optimizer.parameters.weight_decay=0 \
        model.feature_encoder.out_channels=128 \
        model.feature_encoder.proj_dropout=0 model.backbone.dropout=0.5 \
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
        train=true test=false +trainer.enable_progress_bar=false \
        extras.print_config=false extras.enforce_tags=false \
        paths.data_dir="$DATA_DIR" \
        logger=wandb logger.wandb.project="$PROJECT" \
        +logger.wandb.entity="$ENTITY" logger.wandb.group=yelp-edhnn-ctnn \
        +logger.wandb.name="$name" \
        hydra.run.dir="$OUT/ctnn/runs/$name" > "$OUT/logs/$name.log" 2>&1
    log "$name exit $?"
}
(
    for i in 0 1 2 3 4; do
        ours yelp-edhnn-full "yelp_edhnn_full_seed$i" full 0 "${yelp[@]}" \
            --lr "$BEST" --seed "$((42 + i))" --data-seed "$i"
    done
) &
(
    for i in 0 1 2 3 4; do
        ours yelp-edhnn-p1 "yelp_edhnn_p1_seed$i" p1 1 "${yelp[@]}" \
            --lr "$BEST" --seed "$((42 + i))" --data-seed "$i"
    done
) &
(
    ctnn 0 2
    for i in 1 2 3 4; do ctnn "$i" "$((i + 1))" & done
    wait
) &
wait
touch "$OUT/DONE"
