#!/usr/bin/env bash
# Coauthor Physics, SCCNN (clique complex with tetrahedra), CWN (rings up to
# length 4) and EDHNN (one-hop neighbourhood hypergraph), three arms, all
# encoder-first (no lifted input features):
#
#   full   : whole graph on one GPU, TopoBench's lifting and modules
#   dist   : exact halo-distributed, NPROC GPUs
#   ctnn   : Cluster-TNN, TopoBench's partitioned pipeline (paper settings)
#
# Five data seeds each; logged to wandb (topobench-scalability /
# partition-before-lift, group physics-<model>-<arm>). Cluster-TNN seed 0
# runs alone for timing, seeds 1-4 concurrently on separate GPUs.
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_physics_models.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=8
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-4}"
MODELS="${MODELS:-sccnn cwn edhnn}"
ARMS="${ARMS:-full dist ctnn}"
TAG="${TAG:-}"  # e.g. TAG=_p1 with ARMS=dist NPROC=1: our code on one GPU
OUT="${OUT:-logs/distributed/physics_models}"
PROJECT="${WANDB_PROJECT:-partition-before-lift}"
ENTITY="${WANDB_ENTITY:-topobench-scalability}"
mkdir -p "$OUT/logs"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$OUT/.wandb_config}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/.wandb_cache}"

# Cluster-TNN's selected Physics values (paper, Table optuna_hparams); SCCNN
# has none for Physics, so it uses SCN's.
hparams() {  # model -> "lr wd hidden proj_dropout"
    case "$1" in
        sccnn) echo "0.01 0 32 0.3" ;;
        cwn) echo "0.01 0 32 0.2" ;;
        edhnn) echo "0.01 0 128 0.2" ;;  # backbone dropout 0.5 (default)
    esac
}

log() { echo "$(date +%T) $*" >> "$OUT/progress.out"; }

ours() {  # arm model seed
    local arm="$1" model="$2" seed="$3" lr wd hidden pd
    read -r lr wd hidden pd <<< "$(hparams "$model")"
    local name="physics_${model}_${arm}${TAG}_seed${seed}"
    local common=(
        scripts/distributed/train_scn.py --model "$model" --encoder-first
        --dataset coauthor_physics --data-dir "$DATA_DIR"
        --data-seed "$seed" --seed "$((42 + seed))" --lr "$lr"
        --weight-decay "$wd" --hidden "$hidden" --proj-dropout "$pd"
        --out "$OUT/$arm$TAG" --wandb-project "$PROJECT"
        --wandb-entity "$ENTITY" --wandb-group "physics-${model}-${arm}${TAG}"
        --wandb-name "$name"
    )
    if [[ "$arm" == "full" ]]; then
        CUDA_VISIBLE_DEVICES=0 "$PY" "${common[@]}" --mode full \
            > "$OUT/logs/$name.log" 2>&1
    else
        "$TORCHRUN" --nproc_per_node "$NPROC" --master_port 29710 \
            "${common[@]}" --mode dist > "$OUT/logs/$name.log" 2>&1
    fi
    log "$name exit $?"
}

ctnn() {  # model seed gpu
    local model="$1" seed="$2" gpu="$3" lr wd hidden pd
    read -r lr wd hidden pd <<< "$(hparams "$model")"
    local name="physics_${model}_ctnn_seed${seed}"
    local lifting=()
    if [[ "$model" == "edhnn" ]]; then
        lifting=(
            model=hypergraph/edgnn transforms=liftings/graph2hypergraph_default
            "transforms/liftings/graph2hypergraph@transforms.graph2hypergraph_lifting=khop_large_scale"
            transforms.graph2hypergraph_lifting.feature_lifting=null
            "+model.feature_encoder.selected_dimensions=[0]"
        )
    elif [[ "$model" == "cwn" ]]; then
        lifting=(
            model=cell/cwn transforms=liftings/graph2cell_default
            "transforms/liftings/graph2cell@transforms.graph2cell_lifting=rings"
            transforms.graph2cell_lifting.max_cell_length=4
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
        dataset=graph/coauthor_physics_for_partitioning "${lifting[@]}" \
        +model.feature_encoder.encoder_first=true \
        trainer=gpu "trainer.devices=[0]" \
        optimizer.parameters.lr="$lr" optimizer.parameters.weight_decay="$wd" \
        model.feature_encoder.out_channels="$hidden" \
        model.feature_encoder.proj_dropout="$pd" \
        dataset.dataloader_params.batch_size=1 \
        dataset.dataloader_params.num_workers=1 \
        dataset.split_params.split_type=random \
        dataset.split_params.learning_setting=transductive \
        dataset.split_params.data_seed="$seed" seed="$seed" \
        dataset.loader.parameters.stream.q=20 \
        ++dataset.loader.parameters.stream.q_val=20 \
        ++dataset.loader.parameters.stream.q_test=20 \
        dataset.loader.parameters.cluster.num_parts=2000 \
        dataset.loader.parameters.stream.num_workers=1 \
        ++dataset.loader.parameters.stream.cache_num_workers=1 \
        ++dataset.loader.parameters.stream.cache_val=true \
        ++dataset.loader.parameters.stream.val_shuffle=false \
        ++dataset.loader.parameters.stream.cleanup_val_cache=true \
        trainer.max_epochs=300 trainer.min_epochs=1 \
        trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=5 \
        "test_inference.protocols=[batched,ensemble]" \
        test_inference.ensemble_runs=10 test_inference.ensemble_seed="$seed" \
        train=true test=true +trainer.enable_progress_bar=false \
        extras.print_config=false extras.enforce_tags=false \
        paths.data_dir="$DATA_DIR" \
        logger=wandb logger.wandb.project="$PROJECT" \
        +logger.wandb.entity="$ENTITY" \
        logger.wandb.group="physics-${model}-ctnn" \
        +logger.wandb.name="$name" \
        hydra.run.dir="$OUT/ctnn/runs/$name" > "$OUT/logs/$name.log" 2>&1
    local status=$?
    end=$(date +%s.%N)
    echo "$name status=$status start=$start end=$end" >> "$OUT/ctnn_wall.txt"
    log "$name exit $status"
}

for model in $MODELS; do
    for arm in $ARMS; do
        if [[ "$arm" == "ctnn" ]]; then
            ctnn "$model" 0 0
            for seed in 1 2 3 4; do ctnn "$model" "$seed" "$((seed - 1))" & done
            wait
        else
            for seed in 0 1 2 3 4; do ours "$arm" "$model" "$seed"; done
        fi
    done
done
touch "$OUT/DONE"
