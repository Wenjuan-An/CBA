#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory.}"
mode="${1:?Use dg or cd}"
dataset="${2:?Dataset required}"
seed="${3:?Seed required}"
gpu="${4:-${GPU:-0}}"
epoch="${LOAD_EPOCH:-5}"
base="${OUTPUT_ROOT:-./results}/output_img"
model="${base}/imagenet/CBA/xd_shots_16/seed${seed}"
out="${base}/evaluation/CBA/xd_shots_16/${dataset}/seed${seed}"

case "${mode}" in
    dg) config="configs/datasets/xd/${dataset}.yaml"; options=() ;;
    cd) config="configs/datasets/b2n/${dataset}.yaml"; options=(--cd) ;;
    *) echo "Use dg or cd" >&2; exit 1 ;;
esac

if [[ -d "${out}" ]]; then
    echo "Already exists: ${out}"
    exit 0
fi

CUDA_VISIBLE_DEVICES="${gpu}" python train.py \
    --root "${DATA_ROOT}" --seed "${seed}" --trainer CBA \
    --dataset-config-file "${config}" \
    --config-file configs/trainers/CBA/xd.yaml \
    --output-dir "${out}" --model-dir "${model}" --load-epoch "${epoch}" \
    --eval-only --xd "${options[@]}" DATASET.GPT_DIR "${GPT_DIR:-./gpt_data}"
