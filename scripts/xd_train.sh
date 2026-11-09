#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory.}"
gpu="${1:-${GPU:-0}}"
read -r -a seeds <<< "${XD_SEEDS:-1}"

for seed in "${seeds[@]}"; do
    out="${OUTPUT_ROOT:-./results}/output_img/imagenet/CBA/xd_shots_16/seed${seed}"
    if [[ -d "${out}" ]]; then
        echo "Already exists: ${out}"
        continue
    fi

    CUDA_VISIBLE_DEVICES="${gpu}" python train.py \
        --root "${DATA_ROOT}" --seed "${seed}" --trainer CBA \
        --dataset-config-file configs/datasets/b2n/imagenet.yaml \
        --config-file configs/trainers/CBA/xd.yaml \
        --output-dir "${out}" --xd --cd \
        DATASET.GPT_DIR "${GPT_DIR:-./gpt_data}" DATASET.NUM_SHOTS 16
done
