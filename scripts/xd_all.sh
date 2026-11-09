#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
read -r -a SEEDS <<< "${XD_SEEDS:-1}"

bash scripts/xd_train.sh "${GPU}"

for dataset in imagenetv2 imagenet_sketch imagenet_a imagenet_r; do
    for seed in "${SEEDS[@]}"; do
        bash scripts/xd_test.sh dg "${dataset}" "${seed}" "${GPU}"
    done
done

for dataset in caltech101 oxford_pets stanford_cars oxford_flowers food101 fgvc_aircraft sun397 dtd eurosat ucf101; do
    for seed in "${SEEDS[@]}"; do
        bash scripts/xd_test.sh cd "${dataset}" "${seed}" "${GPU}"
    done
done
