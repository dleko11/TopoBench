#!/usr/bin/env bash
# Yelp follow-up for SCN as the simplicial model, plus timed reruns.
#
# 1. Our exact SCN and EDHNN, 5 seeds each, with lean evaluation (summed
#    counts, no training-node diagnostics), so wall times are honest.
#    Settings are the ones already selected: SCN constant lr 1e-2, projection
#    dropout 0.5; EDHNN constant lr 3e-3, projection dropout 0, dropout 0.5.
# 2. Cluster-TNN SCN, encoder-first (the fairness rule every other arm
#    follows), Optuna settings, validation only: seed 0 alone for timing,
#    then seeds 1-4 on separate GPUs.
#
# Logged to wandb (topobench-scalability / partition-before-lift).
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_yelp_timed.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
OUT="${OUT:-logs/distributed/yelp_timed}"
PROJECT="${WANDB_PROJECT:-partition-before-lift}"
ENTITY="${WANDB_ENTITY:-topobench-scalability}"
mkdir -p "$OUT/logs"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$OUT/.wandb_config}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/.wandb_cache}"
log() { echo "$(date +%T) $*" >> "$OUT/progress.out"; }

ours() {  # model seed ARGS...
    local model="$1" seed="$2"
    shift 2
    local group="yelp-${model}-dist-timed"
    local name="yelp_${model}_dist_timed_seed${seed}"
    "$TORCHRUN" --nproc_per_node "$NPROC" --master_port 29750 \
        scripts/distributed/train_scn.py --mode dist --encoder-first \
        --model "$model" --dataset yelp --data-dir "$DATA_DIR" \
        --data-seed "$seed" --seed "$((42 + seed))" --hidden 128 \
        --weight-decay 0 --lr-step 0 --max-epochs 1000 --val-every 20 \
        --patience 6 --out "$OUT/$group/$name" --wandb-project "$PROJECT" \
        --wandb-entity "$ENTITY" --wandb-group "$group" --wandb-name "$name" \
        "$@" > "$OUT/logs/$name.log" 2>&1
    log "$name exit $?"
}

for i in 0 1 2 3 4; do
    ours scn "$i" --lr 0.01 --proj-dropout 0.5
done
for i in 0 1 2 3 4; do
    ours edhnn "$i" --lr 0.003 --proj-dropout 0 --dropout 0.5
done

ctnn() {  # seed gpu
    local seed="$1" gpu="$2" name="yelp_scn_ctnn_seed$1" start end status
    start=$(date +%s.%N)
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m topobench \
        dataset=graph/yelp_for_partitioning model=simplicial/scn \
        transforms=liftings/graph2simplicial_default \
        "transforms/liftings/graph2simplicial@transforms.graph2simplicial_lifting=clique_selective" \
        transforms.graph2simplicial_lifting.complex_dim=2 \
        transforms.graph2simplicial_lifting.feature_lifting=null \
        +model.feature_encoder.encoder_first=true \
        trainer=gpu "trainer.devices=[0]" \
        optimizer.parameters.lr=0.001 optimizer.parameters.weight_decay=0 \
        model.feature_encoder.out_channels=128 \
        model.feature_encoder.proj_dropout=0.3 \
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
        +logger.wandb.entity="$ENTITY" logger.wandb.group=yelp-scn-ctnn \
        +logger.wandb.name="$name" \
        hydra.run.dir="$OUT/ctnn/runs/$name" > "$OUT/logs/$name.log" 2>&1
    status=$?
    end=$(date +%s.%N)
    echo "$name status=$status start=$start end=$end" >> "$OUT/ctnn_wall.txt"
    log "$name exit $status"
}
ctnn 0 0
for i in 1 2 3 4; do ctnn "$i" "$((i - 1))" & done
wait
touch "$OUT/DONE"
