#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory.}"
dataset="${1:?Dataset required}"
seed="${2:?Seed required}"
shots="${3:-16}"
gpu="${4:-${GPU:-0}}"
epoch="${5:-${LOAD_EPOCH:-15}}"
base="${OUTPUT_ROOT:-./results}/output/B2N"
model="${base}/train_base/${dataset}/CBA/shots_${shots}/seed${seed}"
out="${base}/test_new/${dataset}/CBA/shots_${shots}/seed${seed}"

if [[ -d "${out}" ]]; then
    echo "Already exists: ${out}"
    exit 0
fi

CUDA_VISIBLE_DEVICES="${gpu}" python train.py \
    --root "${DATA_ROOT}" --seed "${seed}" --trainer CBA \
    --dataset-config-file "configs/datasets/b2n/${dataset}.yaml" \
    --config-file configs/trainers/CBA/b2n.yaml \
    --output-dir "${out}" --model-dir "${model}" --load-epoch "${epoch}" --eval-only \
    DATASET.GPT_DIR "${GPT_DIR:-./gpt_data}" \
    DATASET.NUM_SHOTS "${shots}" DATASET.SUBSAMPLE_CLASSES new
