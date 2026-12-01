#!/usr/bin/env bash
# Memory tools check, meant for 6 x A100-40GB. Stages (STAGES, in order):
#
#   tests      pytest test/distributed (CPU runtime equivalence + GPU tools)
#   check      float64 equivalence with the full graph on GPUs (amazon_ratings,
#              4 processes, SCN / SCCNN with tetrahedra / CWN / EDHNN)
#   bandwidth  host-GPU copy bandwidth, all GPUs at once
#   yelp       Yelp SCN and CWN on 6 GPUs: CSR + parking (default), without
#              parking, and with activation offload
#   managed    Yelp CWN and SCN on 3 GPUs with and without managed memory,
#              and CWN on 6 GPUs with managed memory (allocator overhead)
#   sccnn      Yelp SCCNN with tetrahedra on 6 GPUs, native then managed
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_memory_check.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PROJECT_ROOT="$PWD" OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
OUT="${OUT:-logs/distributed/memory_check}"
STAGES="${STAGES:-tests check bandwidth yelp managed sccnn}"
mkdir -p "$OUT/logs"
note() { echo "$(date +%T) $*" | tee -a "$OUT/progress.out"; }

run() {  # name nproc ARGS...
    local name="$1" nproc="$2"
    shift 2
    "$TORCHRUN" --nproc_per_node "$nproc" --master_port 29771 \
        scripts/distributed/train_scn.py --mode dist --encoder-first \
        --data-dir "$DATA_DIR" --out "$OUT/$name" "$@" \
        > "$OUT/logs/$name.log" 2>&1
    note "$name exit $?"
}

yelp=(--dataset yelp --hidden 128 --lr-step 0 --seed 42 --max-epochs 4
      --val-every 2 --patience 5)
cwn=(--model cwn --ring-length 3 --lr 0.003 --weight-decay 0.0001
     --proj-dropout 0)
scn=(--model scn --lr 0.01 --weight-decay 0 --proj-dropout 0.5)
sccnn=(--model sccnn --complex-dim 3 --lr 0.01 --weight-decay 0
       --proj-dropout 0.5)

for stage in $STAGES; do
    note "stage $stage"
    case "$stage" in
    tests)
        "$PY" -m pytest -q test/distributed > "$OUT/logs/tests.log" 2>&1
        note "tests exit $? ($(tail -1 "$OUT/logs/tests.log"))"
        ;;
    check)
        for model in scn sccnn cwn edhnn; do
            "$TORCHRUN" --nproc_per_node 4 --master_port 29772 \
                scripts/distributed/train_scn.py --mode check \
                --encoder-first --dataset amazon_ratings --model "$model" \
                --check-steps 3 --check-sync --data-dir "$DATA_DIR" \
                --out "$OUT/check_$model" \
                > "$OUT/logs/check_$model.log" 2>&1
            note "check $model exit $? $(grep -o "'max_logit_diff': [^,]*, 'max_grad_diff': [^}]*" "$OUT/logs/check_$model.log" | tail -1)"
        done
        ;;
    bandwidth)
        "$TORCHRUN" --nproc_per_node 6 --master_port 29773 \
            scripts/distributed/host_bandwidth.py --gb 4 \
            > "$OUT/logs/bandwidth.log" 2>&1
        note "bandwidth exit $?"
        grep "^rank" "$OUT/logs/bandwidth.log" | tee -a "$OUT/progress.out"
        ;;
    yelp)
        run yelp_scn 6 "${yelp[@]}" "${scn[@]}"
        run yelp_cwn 6 "${yelp[@]}" "${cwn[@]}"
        run yelp_cwn_nopark 6 "${yelp[@]}" "${cwn[@]}" --no-park-idle-graph
        run yelp_scn_offload 6 "${yelp[@]}" "${scn[@]}" --offload-activations
        run yelp_cwn_offload 6 "${yelp[@]}" "${cwn[@]}" --offload-activations
        ;;
    managed)
        run yelp_cwn_3gpu 3 "${yelp[@]}" "${cwn[@]}"
        run yelp_cwn_3gpu_managed 3 "${yelp[@]}" "${cwn[@]}" --managed-memory
        run yelp_scn_3gpu 3 "${yelp[@]}" "${scn[@]}"
        run yelp_scn_3gpu_managed 3 "${yelp[@]}" "${scn[@]}" --managed-memory
        run yelp_cwn_managed 6 "${yelp[@]}" "${cwn[@]}" --managed-memory
        ;;
    sccnn)
        run yelp_sccnn 6 "${yelp[@]}" "${sccnn[@]}" --max-epochs 2
        run yelp_sccnn_managed 6 "${yelp[@]}" "${sccnn[@]}" --max-epochs 2 \
            --managed-memory
        ;;
    esac
done

"$PY" scripts/distributed/summarise_memory.py "$OUT" | tee "$OUT/summary.txt"
touch "$OUT/DONE"
