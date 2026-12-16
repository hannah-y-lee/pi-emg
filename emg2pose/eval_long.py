
import argparse
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import tqdm
from omegaconf import DictConfig, OmegaConf, open_dict

from emg2pose.batch_test_analysis import (
    _find_latest_version_dir,
    _force_full_torch_load,
    _load_config,
    _select_checkpoint,
    find_log_dirs,
)
from emg2pose.constants import (
    EMG_SAMPLE_RATE,
    LANDMARKS,
    NO_MOVEMENT_LANDMARKS,
)
from emg2pose.kinematics import (
    TorchHandModel,
    forward_kinematics,
    load_default_hand_model,
)
from emg2pose.lightning import Emg2PoseModule, WindowedEmgDataset
from emg2pose.train import make_lightning_module

DEFAULT_SPLIT = "test"
DEFAULT_TASKS = [
    {
        "name": "tracking",
        "provide_initial_pos": True,
        "initial_pos_dropout_prob": 0.0,
        "reset_decoder_state": False,
        "constant_prev_state": False,
        "ablate_feedback": True,
        "task_weight": 0.875,
    },
    {
        "name": "regression",
        "provide_initial_pos": False,
        "initial_pos_dropout_prob": 0.0,
        "reset_decoder_state": False,
        "constant_prev_state": False,
        "ablate_feedback": True,
        "task_weight": 0.125,
    }
]
TASKS_DICT = {
    "tracking": DEFAULT_TASKS[0],
    "regression": DEFAULT_TASKS[1],
}

def eval_long(
    log_dir: str | Path,
    max_T: int = 60 * EMG_SAMPLE_RATE,
    device: str | int | torch.device = 'cpu',
    downsampling: int = 40, # for faster landmark distance
    split: str = "test",
    generalizations: Sequence[str] = ('user', 'user_stage', 'stage'),
    specific_task: str | None = None
) -> dict[str, dict[str, dict[str, dict[str, torch.Tensor]]]]:
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    log_dir = Path(log_dir).expanduser()
    _force_full_torch_load()
    config: DictConfig = _load_config(log_dir) # type: ignore
    if config.get("data_location", ""):
        data_dir = Path(config.data_location).expanduser()
    else:
        data_dir = Path('~/emg2pose_data').expanduser()
    metadata_df = pd.read_csv(data_dir / 'metadata.csv')
    metadata_df = metadata_df.query(f"split == '{split}'")
    if config.get("tasks", None) is None:
        with open_dict(config):
            config["tasks"] = DEFAULT_TASKS

    version_dir = _find_latest_version_dir(log_dir)
    assert version_dir is not None
    ckpt_dir = version_dir / "checkpoints"
    tasks: list[dict[str, Any]] = config.get("tasks", [])

    if specific_task is not None:
        tasks = [t for t in tasks if t["name"] == specific_task]
    print(f'{tasks = }')

    device = torch.device(device)
    hand_model = TorchHandModel(load_default_hand_model()).to(device)
    lm_idxs = [lm.index for lm in LANDMARKS if lm.name not in NO_MOVEMENT_LANDMARKS]

    results = {
        task["name"]: {
            generalization: {
                'error_sums': {
                    'ae': torch.zeros(max_T, device=device),
                    'ld': torch.zeros(math.ceil(max_T / downsampling), device=device),
                },
                'mask_counts': {
                    'ae': torch.zeros(max_T, device=device),
                    'ld': torch.zeros(math.ceil(max_T / downsampling), device=device),
                }
            } for generalization in generalizations
        } for task in tasks
    }

    for task in tasks:
        task_name = task["name"]
        print(f'Running {task_name = }')

        ckpt_path: Path = Path(_select_checkpoint(ckpt_dir, task_name)) # type: ignore
        module: Emg2PoseModule = make_lightning_module(config) # type: ignore
        module: Emg2PoseModule = module.__class__.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            network_conf=config.pose_module,
            optimizer_conf=config.optimizer,
            lr_scheduler_conf=config.lr_scheduler,
            provide_initial_pos=config.provide_initial_pos,
            initial_pos_dropout_prob=config.get("initial_pos_dropout_prob", 0.0),
            loss_weights=config.loss_weights,
            tasks=config.get("tasks"),
            joint_angle_norm=config.get("joint_angle_norm"),
            output_scale_schedule=config.get("output_scale_schedule"),
            adaptive_low_pass_betas=None,
            adaptive_low_pass_freq=50.0,
        )
        module = module.to(device)
        module = module.eval()
        left_context: int = module.model.network.left_context # type: ignore


        for generalization in generalizations:
            print(f'Running {generalization = }')
            skipped = []
            fnames = sorted((metadata_df[metadata_df['generalization'] == generalization])['filename'])
            for fname in tqdm.tqdm(fnames):
                dset = WindowedEmgDataset(
                    (data_dir / fname).with_suffix('.hdf5'),
                    window_length=None,
                )
                dataloader = torch.utils.data.DataLoader(dset)
                batch = next(iter(dataloader))

                # Prune start of batch based on no_ik_failure,
                # In order that initial pos is never zero.
                if not batch['no_ik_failure'][0, left_context:None].any():
                    skipped.append(fname)
                    continue
                start = torch.argmax(batch['no_ik_failure'][0, left_context:None].float()).item()
                if start > 0:
                    w = int(EMG_SAMPLE_RATE / 60.0)
                    is_nonzero = batch['no_ik_failure'][0, left_context:None].detach().cpu().numpy().astype(bool)
                    windows = np.lib.stride_tricks.sliding_window_view(is_nonzero, window_shape=w)
                    valid_windows = np.all(windows, axis=1)
                    start = np.argmax(valid_windows.astype(int)) + w - 1
                    batch["emg"] = batch["emg"][:, :, start:None] # BCT
                    batch["joint_angles"] = batch["joint_angles"][:, :, start:None] # BCT
                    batch["no_ik_failure"] = batch["no_ik_failure"][:, start:None] # BT
                    batch["window_start_idx"] += start
                assert bool(batch["no_ik_failure"][0, left_context])
            
                task_batch = dict(batch)
                task_batch["no_ik_failure"] = module.update_ik_failure_mask(
                    batch["no_ik_failure"], provide_initial_pos=task["provide_initial_pos"]
                )
                for key in task_batch:  # noqa: PLC0206
                    if isinstance(task_batch[key], torch.Tensor):
                        task_batch[key] = task_batch[key].to(device)

                with torch.inference_mode():
                    out = module.forward(task_batch, task)
                pred = out[0][0].detach() # DT
                target = out[1][0].detach() # DT
                mask = out[2][0].detach() # T

                ae = torch.abs(pred - target).mean(-2) # T
                
                T = min(len(ae), len(results[task_name][generalization]['error_sums']['ae']))
                results[task_name][generalization]['error_sums']['ae'][0:T] += ae[0:T]*mask[0:T]
                results[task_name][generalization]['mask_counts']['ae'][0:T] += mask[0:T]

                pred_ds = pred[:, ::downsampling]
                target_ds = target[:, ::downsampling]
                mask_ds = mask[::downsampling]

                pred_pos = forward_kinematics(pred_ds[None], hand_model)[0] # type: ignore # -> (batch, time, landmark, xyz)
                target_pos = forward_kinematics(target_ds[None], hand_model)[0] # type: ignore # -> (batch, time, landmark, xyz)

                distances = torch.linalg.norm(pred_pos[:, lm_idxs] - target_pos[:, lm_idxs], dim=-1) # (time, landmark)
                mean_distances = distances.mean(1) # T
                T_ds = min(len(mean_distances), len(results[task_name][generalization]['error_sums']['ld']))

                results[task_name][generalization]['error_sums']['ld'][0:T_ds] += mean_distances[0:T_ds] * mask_ds[0:T_ds]
                results[task_name][generalization]['mask_counts']['ld'][0:T_ds] += mask_ds[0:T_ds]
            print(f'skipped {len(skipped)}: {skipped}')
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Run test_analysis across multiple log folders."
    )
    parser.add_argument("log_dirs", nargs="+", help="Log directories to analyze")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--auto_task", action="store_true")
    args = parser.parse_args()

    device = args.device
    for log_dir in args.log_dirs:
        for sub_log_dir in find_log_dirs(log_dir):
            print(f'Running evaluation for {sub_log_dir}')

            task = None
            if args.auto_task:
                for t in ["tracking", "regression"]:
                    if t in sub_log_dir.name:
                        task = t
                        print(f'Found auto task {task = }.')
                        break
            results = eval_long(sub_log_dir, device=device, specific_task=task)
            torch.save(results, sub_log_dir / 'long_results.pt')
            print(f'Saved to {sub_log_dir / "long_results.pt"}')
    pass  # noqa: PIE790

if __name__ == '__main__':
    main()