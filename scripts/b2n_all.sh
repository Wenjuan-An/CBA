#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
LOAD_EPOCH="${LOAD_EPOCH:-15}"

for dataset in eurosat; do
    for shots in 16; do
        for seed in 1 2 3; do
            echo "Training: ${dataset}, ${shots} shots, seed ${seed}, GPU ${GPU}"
            bash scripts/b2n_train.sh "${dataset}" "${seed}" "${shots}" "${GPU}"

            echo "Evaluating: ${dataset}, ${shots} shots, seed ${seed}, epoch ${LOAD_EPOCH}"
            bash scripts/b2n_test.sh "${dataset}" "${seed}" "${shots}" "${GPU}" "${LOAD_EPOCH}"
        done
    done
done
