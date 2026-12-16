#!/usr/bin/env bash

cd ${HOME}/pi-emg
echo $(which python)
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES="0"
export HYDRA_FULL_ERROR=1
export USE_ABLATION_SHORTCUT=1
ulimit -n 26000

# Runs eval on longer windows, with at most one window per file
uv run -m emg2pose.eval_long \
    "logs/trained" \
    --device "cuda:0"
