#!/usr/bin/env bash
# Memory and speed probe on Yelp for SCCNN (clique complex with tetrahedra),
# CWN (rings up to length 3) and EDHNN (one-hop hypergraph), exact and
# encoder-first on NPROC GPUs: a few epochs each, records peak GPU memory.
#
#   PY=... TORCHRUN=... DATA_DIR=... bash scripts/distributed/run_yelp_probe.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
TORCHRUN="${TORCHRUN:-torchrun}"
DATA_DIR="${DATA_DIR:-datasets}"
NPROC="${NPROC:-6}"
HIDDEN="${HIDDEN:-128}"
MODELS="${MODELS:-edhnn cwn sccnn}"
OUT="${OUT:-logs/distributed/yelp_probe}"
mkdir -p "$OUT/logs"
for model in $MODELS; do
    extra=()
    case "$model" in
        sccnn) extra=(--complex-dim 3) ;;
        cwn) extra=(--ring-length 3) ;;
    esac
    name="${model}_h${HIDDEN}_P${NPROC}"
    "$TORCHRUN" --nproc_per_node "$NPROC" --master_port 29720 \
        scripts/distributed/train_scn.py --mode dist --encoder-first \
        --model "$model" "${extra[@]}" --dataset yelp --data-dir "$DATA_DIR" \
        --hidden "$HIDDEN" --lr 0.001 --lr-step 0 --max-epochs 4 \
        --val-every 4 --patience 1 --out "$OUT/$name" \
        > "$OUT/logs/$name.log" 2>&1
    echo "$(date +%T) $name exit $?" >> "$OUT/progress.out"
done
touch "$OUT/DONE"
