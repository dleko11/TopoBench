#!/usr/bin/env bash
# Yelp follow-up for SCN as the simplicial model, plus timed reruns.
#
# 1. Our exact SCN and EDHNN, 5 seeds each, with lean evaluation (summed
#    counts, no training-node diagnostics), so wall times are honest.
#    Settings are the ones already selected: SCN constant lr 1e-2, projection
#    dropout 0.5; EDHNN constant lr 3e-3, projection dropout 0, dropout 0.5.
# 2. Cluster-TNN SCN and EDHNN, encoder-first (the fairness rule every other
#    arm follows; for EDHNN, node features only), Optuna settings, with test
#    (batched and 10-pass ensemble): seed 0 of each model first, then seeds
#    1-4, one run per GPU.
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

ctnn() {  # model seed gpu
    local model="$1" seed="$2" gpu="$3" name="yelp_${1}_ctnn_seed$2" settings
    if [[ "$model" == "scn" ]]; then
        settings=(
            model=simplicial/scn transforms=liftings/graph2simplicial_default
            "transforms/liftings/graph2simplicial@transforms.graph2simplicial_lifting=clique_selective"
            transforms.graph2simplicial_lifting.complex_dim=2
            transforms.graph2simplicial_lifting.feature_lifting=null
            +model.feature_encoder.encoder_first=true
            optimizer.parameters.lr=0.001 model.feature_encoder.proj_dropout=0.3
        )
    else
        settings=(
            model=hypergraph/edgnn transforms=liftings/graph2hypergraph_default
            "transforms/liftings/graph2hypergraph@transforms.graph2hypergraph_lifting=khop_large_scale"
            transforms.graph2hypergraph_lifting.feature_lifting=null
            "+model.feature_encoder.selected_dimensions=[0]"
            optimizer.parameters.lr=0.0001 model.feature_encoder.proj_dropout=0
            model.backbone.dropout=0.5
        )
    fi
    local start end status
    start=$(date +%s.%N)
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m topobench \
        dataset=graph/yelp_for_partitioning "${settings[@]}" \
        trainer=gpu "trainer.devices=[0]" \
        optimizer.parameters.weight_decay=0 \
        model.feature_encoder.out_channels=128 \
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
        "test_inference.protocols=[batched,ensemble]" \
        +trainer.enable_progress_bar=false extras.enforce_tags=false \
        paths.data_dir="$DATA_DIR" \
        logger=wandb logger.wandb.project="$PROJECT" \
        +logger.wandb.entity="$ENTITY" logger.wandb.group="yelp-${model}-ctnn" \
        +logger.wandb.name="$name" \
        hydra.run.dir="$OUT/ctnn/runs/$name" > "$OUT/logs/$name.log" 2>&1
    status=$?
    end=$(date +%s.%N)
    echo "$name status=$status start=$start end=$end" >> "$OUT/ctnn_wall.txt"
    log "$name exit $status"
}

ctnn scn 0 0 &
ctnn edhnn 0 1 &
wait
queue=()
for model in scn edhnn; do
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
