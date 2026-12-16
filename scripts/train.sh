#!/usr/bin/env bash

cd ${HOME}/pi-emg
echo $(which python)
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES="0"
export HYDRA_FULL_ERROR=1
export USE_ABLATION_SHORTCUT=1
ulimit -n 26000

for SEED in 42
do
    for EXPERIMENT in "U-map_film_delta-cat" "US-map_film_delta-cat" "S-map_film_delta-cat"
    do
        uv run ${HOME}/pi-emg/emg2pose/train.py \
            --config-dir "${HOME}/pi-emg/config" \
            --config-name "base" \
            --multirun \
            hydra.sweep.dir="logs/${EXPERIMENT}" \
            hydra.sweep.subdir="$\{hydra.job.override_dirname\}" \
            num_workers=4 \
            experiment=${EXPERIMENT} \
            seed=${SEED}
    done
done
