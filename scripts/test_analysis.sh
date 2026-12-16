#!/usr/bin/env bash

cd ${HOME}/pi-emg
echo $(which python)
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES="0"
export HYDRA_FULL_ERROR=1
export USE_ABLATION_SHORTCUT=1
ulimit -n 26000

EXPERIMENT="U-map_film_delta-cat"

uv run -m emg2pose.test_analysis \
    --config-dir "${HOME}/pi-emg/config" \
    --config-name "base" \
    data_location=${HOME}/emg2pose_data \
    experiment=${EXPERIMENT} \
    checkpoint="'fill_in_the_checkpoint'"
