# PI-EMG: Enhancing Surface Electromyographic Decoding using Privileged Information

This repository contains code for our paper, which improves streaming-compatible hand-pose estimation on the public Meta emg2pose benchmark using position and delta-position output prediction, multitask training, and metadata-conditioned layers (McLayers).
Our final model, PI-EMG, uses Delta-Position prediction, multi-task training, causal TFiLM layers, and metadata-conditioned layers (McLayers) to reduce decoding errors by 8.8% - 16.4%.

This is not a release of the emg2pose dataset. The dataset and original Meta checkpoints should be obtained from the public emg2pose release. This codebase builds on Meta's emg2pose implementation and adds the experiment configurations, model variants, and evaluation scripts used in our paper.

The release supports:

- training position-decoding, velocity-decoding, and delta-position-decoding models;
- training single-task and Tracking/Regression multitask models;
- training and evaluating models with user idx and sample idx used as privileged information, implemented as McLayers
- evaluating multitask models with and without autoregressive feedback;
- evaluating Meta's original `emg2pose` and `vemg2pose` checkpoints in the same pipeline;
- running grouped test-set evaluation under the original `user_stage`, `user`, and `stage` generalization splits;
- running adaptive causal low-pass filtering analysis.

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
| `emg2pose/scripts/` | Convenience files for training PI-EMG models |


## Setup

```shell
cd pi-emg
uv sync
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

PI-EMG experiment configs are listed as `config/experiment/U-map_film_delta-cat.yaml`, `config/experiment/S-map_film_delta-cat.yaml`, and `config/experiment/US-map_film_delta-cat.yaml` experiments, and can be trained using `scripts/train.sh`.

Experiment configs for single-task (ST) vs multi-task (MT) models are formatted as `FINAL_*.yaml` files in `config/experiment`, excluding the exploratory `FINAL_5hzdata_*` configs.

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


Configs for other multi-task models include, but are not limited to:
| Paper row | experiment config |
| --- | --- |
| Delta MT -FB | `delta` |
| Delta MT +FB | `delta_feedback-p` |
| Delta MT +FB-Delta | `delta_feedback` |
| Delta +eU | `eU-map_delta` |
| Delta +fU | `fU-map_delta` |
| Delta +U | `U-map_delta` |
| Delta +S | `S-map_delta` |
| Delta +U +S | `US-map_delta` |
| Delta +TFiLM | `film_delta-cat` |
| PI-EMG-U | `U-map_film_delta-cat` |
| PI-EMG-S | `S-map_film_delta-cat` |
| PI-EMG-US | `US-map_film_delta-cat` |

Session maps are called A-map to distinguish from S-map; the choice of the letter 'A' has no meaning.

## Training

### DeltaPos, PI-EMG
Training DeltaPos and PI-EMG models: see `scripts/train.sh`.

### Pos, Vel
Training single-task and multi-task position and velocity models:

```shell
# seed is optional; delete the line to use the default seed.
uv run -m emg2pose.train \
  train=True \
  eval=False \
  experiment=FINAL_pos_tracking_lstm_scale1e-1_warmup_cosine150_lr1e-3 \
  seed=43 \
  data_location=/path/to/emg2pose_dataset
```

Multitask runs save task-specific checkpoints such as `tracking-*.ckpt` and `regression-*.ckpt`.

## Evaluating Final Runs

`emg2pose.batch_test_analysis` is the main grouped test evaluation script used for final model results (see `scripts/batch_test_analysis.sh`).

```shell
uv run -m emg2pose.batch_test_analysis \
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

By default, windows with IK failures are skipped. Pass `--include-ik-failures` only if intentionally evaluating those windows; evaulation may fail when doing so, especially for tracking task evaluation, due to the lack of a valid initial pose.

## Low-Pass Analysis

Use `batch_low_pass_analysis.py` for the adaptive causal low-pass sweep used in the smoothness/accuracy analysis:

```shell
uv run -m emg2pose.batch_low_pass_analysis \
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
uv run -m emg2pose.batch_low_pass_analysis \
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
uv run -m emg2pose.train \
  train=False \
  eval=True \
  experiment=tracking_vemg2pose \
  data_location=/path/to/emg2pose_dataset \
  checkpoint=/path/to/tracking_vemg2pose.ckpt
```

Pretrained checkpoints can be downloaded from <https://github.com/facebookresearch/emg2pose>.
For grouped paper-style CSVs, place the checkpoint in a Hydra log directory with its saved config and run `batch_test_analysis.py` on that log directory.

## Tests

```shell
uv run pytest emg2pose/tests
```

## License and Attribution

This release builds on Meta's emg2pose codebase and includes UmeTrack code used for forward kinematics and landmark metrics. See `LICENSE` and `emg2pose/UmeTrack/LICENSE` for license details.

## Citation

Please cite our paper when using this code. Please also cite the original emg2pose benchmark when using the emg2pose dataset or original Meta models.
