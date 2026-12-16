#!/usr/bin/env bash

cd ${HOME}/pi-emg
echo $(which python)
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES="0"
export HYDRA_FULL_ERROR=1
export USE_ABLATION_SHORTCUT=1
ulimit -n 26000

export DEFAULT_IDX_AT_TEST_TIME="0" # 1 for standard, 0 for user parameters

# Runs batch_test_analysis on all found subdirectories.
# Automatically selects best tracking and regression checkpoints.
uv run -m emg2pose.batch_test_analysis \
    "logs" \
    --batch-size 64 \
    --generalization stage