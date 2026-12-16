# Revisiting emg2pose: Training and Evaluation Code

This repository contains code for our paper revisiting output parameterization, multitask training, autoregressive feedback, and causal filtering for streaming-compatible hand-pose estimation on the public Meta emg2pose benchmark.

This is not a release of the emg2pose dataset. The dataset and original Meta checkpoints should be obtained from the public emg2pose release. This codebase builds on Meta's emg2pose implementation and adds the experiment configurations, model variants, and evaluation scripts used in our paper.

The release supports:

- training position-decoding and velocity-decoding models;
- training single-task and Tracking/Regression multitask models;
- evaluating multitask models with and without autoregressive feedback;
- evaluating Meta's original `emg2pose` and `vemg2pose` checkpoints in the same pipeline;
- running grouped test-set evaluation under the original `user_stage`, `user`, and `stage` generalization splits;
- running the adaptive causal low-pass filtering analysis.

## Contents

| Path | Purpose |
| --- | --- |
| `emg2pose/train.py` | Hydra entry point for model training and simple validation/test evaluation. |
| `emg2pose/batch_test_analysis.py` | Batch test evaluation used for the final result tables. |
| `emg2pose/batch_low_pass_analysis.py` | Adaptive low-pass beta sweep used for the smoothness/accuracy analysis. |
| `emg2pose/test_analysis.py` | Shared evaluator used by the batch scripts. Users normally call the batch scripts directly. |
| `config/experiment/` | Experiment configs for our final models and Meta-compatible baselines. |
| `config/` | Supporting Hydra configs for data loading, networks, optimizers, transforms, and pose modules. |
| `emg2pose/UmeTrack/` | Forward-kinematics utilities used by landmark-distance metrics. |


## Setup

```shell
cd emg2pose_neurips_release

conda env create -f environment.yml
conda activate emg2pose

pip install -e .
pip install -e emg2pose/UmeTrack
```

## Data

Download the public emg2pose dataset from Meta's release and unpack it outside this repository. The commands below expect a dataset directory containing `metadata.csv` and session HDF5 files:

```text
/path/to/emg2pose_dataset/
  metadata.csv
  <session>.hdf5
  ...
```

Pass the dataset location with:

```shell
data_location=/path/to/emg2pose_dataset
```

The evaluation scripts use the `split` and `generalization` columns in `metadata.csv`. Our paper reports results for the original emg2pose generalization conditions: `user_stage`, `user`, and `stage`.

## Experiment Configs

The final experiment configs are the `FINAL_*.yaml` files in `config/experiment`, excluding the exploratory `FINAL_5hzdata_*` configs.

| Paper row | Tracking config | Regression config |
| --- | --- | --- |
| Pos ST | `FINAL_pos_tracking_lstm_scale1e-1_warmup_cosine150_lr1e-3` | `FINAL_pos_regression_lstm_scale1_warmup_cosine150_lr1e-3` |
| Vel ST | `FINAL_vel_tracking_lstm_scale1e-2_warmup_cosine150_lr1e-3` | `FINAL_vel_regression_lstm_scale1_warmup_cosine150_lr1e-3` |
| Pos MT | `FINAL_pos_multitask_tracking_regression_w875_125_lstm_scale1e-1_warmup_cosine150_lr1e-3` | `FINAL_pos_multitask_tracking_regression_w875_125_lstm_scale1e-1_warmup_cosine150_lr1e-3` |
| Vel MT | `FINAL_vel_multitask_tracking_regression_w875_125_lstm_scale1e-2_warmup_cosine150_lr1e-3` | `FINAL_vel_multitask_tracking_regression_w875_125_lstm_scale1_warmup_cosine150_lr1e-3` |
| Pos MT -FB | `FINAL_pos_multitask_tracking_regression_w875_125_ablate_feedback_lstm_scale1e-1_warmup_cosine150_lr1e-3` | `FINAL_pos_multitask_tracking_regression_w875_125_ablate_feedback_lstm_scale1e-1_warmup_cosine150_lr1e-3` |
| Vel MT -FB | `FINAL_vel_multitask_tracking_regression_w875_125_ablate_feedback_lstm_scale1e-2_warmup_cosine150_lr1e-3` | `FINAL_vel_multitask_tracking_regression_w875_125_ablate_feedback_lstm_scale1e-2_warmup_cosine150_lr1e-3` |

We also include configs for evaluating Meta's original checkpoints under our evaluation scripts:

| Model | Config |
| --- | --- |
| Salter et al. emg2pose, Tracking | `tracking_emg2pose` |
| Salter et al. vemg2pose, Tracking | `tracking_vemg2pose` |
| Salter et al. emg2pose, Regression | `regression_emg2pose` |
| Salter et al. vemg2pose, Regression | `regression_vemg2pose` |

Several additional `FINAL_*` configs are included for the output-scale and multitask-weight sweeps described in the paper. The table above lists the final configs used for the main result table.

## Training

Train one final model:

```shell
python -m emg2pose.train \
  train=True \
  eval=False \
  experiment=FINAL_pos_tracking_lstm_scale1e-1_warmup_cosine150_lr1e-3 \
  data_location=/path/to/emg2pose_dataset
```

Train a specific seed:

```shell
python -m emg2pose.train \
  train=True \
  eval=False \
  experiment=FINAL_pos_tracking_lstm_scale1e-1_warmup_cosine150_lr1e-3 \
  seed=43 \
  data_location=/path/to/emg2pose_dataset
```

Hydra writes runs to `logs/<date>/<time>/`. Checkpoints are saved under `lightning_logs/version_*/checkpoints/`. Multitask runs save task-specific checkpoints such as `tracking-*.ckpt` and `regression-*.ckpt`.

## Evaluating Final Runs

`emg2pose.batch_test_analysis` is the main grouped test evaluation script used for final model results.

```shell
python -m emg2pose.batch_test_analysis \
  logs/2026-03-04/12-00-00 \
  logs/2026-03-04/13-00-00 \
  --split test \
  --batch-size 32 \
  --window-length 10000
```

For each log directory, the script loads the saved Hydra config, finds the latest Lightning checkpoint directory, selects task-specific checkpoints when present, evaluates by `generalization` and `user`, and writes:

```text
<task>_results.csv
<task>_results_summary.csv
```

By default, windows with IK failures are skipped. Pass `--include-ik-failures` only if intentionally evaluating those windows.

## Low-Pass Analysis

Use `batch_low_pass_analysis.py` for the adaptive causal low-pass sweep used in the smoothness/accuracy analysis:

```shell
python -m emg2pose.batch_low_pass_analysis \
  logs/2026-03-04/12-00-00 \
  logs/2026-03-04/13-00-00 \
  --split test \
  --batch-size 32 \
  --window-length 10000
```

Default beta values:

```text
0.1 0.2 0.3 0.5 1.0 1.5 2.0 3.0 4.0 5.0 7.5 10.0
```

Custom sweep:

```shell
python -m emg2pose.batch_low_pass_analysis \
  logs/2026-03-04/12-00-00 \
  --betas 0.1 0.3 1.0 3.0 10.0
```

Outputs:

```text
<task>_low_pass_results.csv
<task>_low_pass_results_summary.csv
```

Use `--skip-existing` to avoid recomputing low-pass outputs that are already present.

## Evaluating Meta Checkpoints

To evaluate Meta's original checkpoints with this pipeline, use the matching Meta-compatible config:

```shell
python -m emg2pose.train \
  train=False \
  eval=True \
  experiment=tracking_vemg2pose \
  data_location=/path/to/emg2pose_dataset \
  checkpoint=/path/to/tracking_vemg2pose.ckpt
```

For grouped paper-style CSVs, place the checkpoint in a Hydra log directory with its saved config and run `batch_test_analysis.py` on that log directory.

## Tests

```shell
pytest emg2pose/tests
```

## License and Attribution

This release builds on Meta's emg2pose codebase and includes UmeTrack code used for forward kinematics and landmark metrics. See `LICENSE` and `emg2pose/UmeTrack/LICENSE` for license details.

## Citation

Please cite our paper when using this code. Please also cite the original emg2pose benchmark when using the emg2pose dataset or original Meta models.
