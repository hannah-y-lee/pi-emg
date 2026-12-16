# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from emg2pose import utils
from emg2pose.data import WindowedEmgDataset
from emg2pose.mapping import UserMap
from emg2pose.metrics import get_default_metrics
from emg2pose.pose_modules import BasePoseModule

log = logging.getLogger(__name__)

class IndexedConcatDataset(ConcatDataset):
    def __init__(
        self,
        datasets: Iterable[Dataset],
        shuffle_user_idx: bool = False, # As a control
        shuffle_side: bool = False,
        user_idx_key: str = 'user',
        side_key: str = 'side',
        random_user_idx: bool = False, # As a control
        **kwargs,
    ) -> None:
        super().__init__(datasets=datasets)
        self.shuffle_user_idx = shuffle_user_idx
        self.user_idx_arr = None
        self.user_idx_key = user_idx_key
        self.user_idx_permutation = None # We share the permutation across both user and side
        self.random_user_idx = random_user_idx

        # NOTE: you cannot shuffle side without also shuffling user_idx
        # They are shuffled jointly, i.e. we shuffle the pairs rather than independently.
        self.shuffle_side = shuffle_side
        self.side_arr = None
        self.side_key = side_key

        if self.shuffle_user_idx or self.random_user_idx:
            seed = int(os.environ.get('SEED', '42'))
            log.info(f'Generating user_idx shuffling with seed {seed}.')
            user_idx_list = []
            side_list = []
            for dataset in self.datasets:
                assert isinstance(dataset, WindowedEmgDataset)
                user_idx_list.append(torch.full((len(dataset),), dataset.user_idx, dtype=torch.int32))
                side_list.append(torch.full((len(dataset),), dataset.session.side, dtype=torch.int32))
            self.user_idx_arr = torch.hstack(user_idx_list)
            self.side_arr = torch.hstack(side_list)
            
            g = torch.Generator().manual_seed(seed)
            self.user_idx_permutation = torch.randperm(len(self.user_idx_arr), generator=g)

            self.user_idx_arr = [int(i) for i in self.user_idx_arr]
            self.side_arr = [int(i) for i in self.side_arr]
            self.user_idx_permutation = [int(i) for i in self.user_idx_permutation]
        return  # noqa: PLR1711

    def __getitem__(self, idx):
        """Note: this will allow indexing of items greater than self.__len__()"""
        data: dict = super().__getitem__(idx)
        assert isinstance(data, dict)
        data['_sample_idx'] = idx

        if self.shuffle_user_idx and self.user_idx_arr is not None and self.user_idx_permutation is not None:
            data[self.user_idx_key] = self.user_idx_arr[self.user_idx_permutation[idx]]
            if self.shuffle_side and self.side_arr is not None:
                data[self.side_key] = self.side_arr[self.user_idx_permutation[idx]]
        if self.random_user_idx and self.user_idx_arr:
            new_idx = int(torch.randint(0, len(self.user_idx_arr), ()).item())
            data[self.user_idx_key] = self.user_idx_arr[new_idx]
            if self.side_arr is not None:
                data[self.side_key] = self.side_arr[new_idx]
        return data

class WindowedEmgDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        val_test_window_length: int | None = None,
        skip_ik_failures: bool = False,
        normalize_per_session: bool = False,
        session_stats_path: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.val_test_window_length = val_test_window_length or window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transforms = None
        self.val_transforms = None
        self.test_transforms = None

        self.skip_ik_failures = skip_ik_failures
        self.normalize_per_session = normalize_per_session
        self.session_stats_path = session_stats_path
        self.session_stats = None
        self.kwargs = kwargs

    def setup(self, stage: str | None = None) -> None:
        if self.session_stats_path and self.session_stats is None:
            self.session_stats = utils.load_session_stats(self.session_stats_path)

        self.train_dataset = IndexedConcatDataset(
            [
                WindowedEmgDataset(
                    hdf5_path,
                    transform=self.train_transforms,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                    skip_ik_failures=self.skip_ik_failures,
                    normalize_per_session=self.normalize_per_session,
                    session_stats=self.session_stats,
                )
                for hdf5_path in self.train_sessions
            ],
            **self.kwargs,
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEmgDataset(
                    hdf5_path,
                    transform=self.val_transforms,
                    window_length=self.val_test_window_length,
                    padding=self.padding,
                    jitter=False,
                    skip_ik_failures=self.skip_ik_failures,
                    normalize_per_session=self.normalize_per_session,
                    session_stats=self.session_stats,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEmgDataset(
                    hdf5_path,
                    transform=self.test_transforms,
                    window_length=self.val_test_window_length,
                    padding=(0, 0),
                    jitter=False,
                    skip_ik_failures=self.skip_ik_failures,
                    normalize_per_session=self.normalize_per_session,
                    session_stats=self.session_stats,
                )
                for hdf5_path in self.test_sessions
            ]
        )
        log.info(f'{len(self.train_dataset) = }')

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=(self.num_workers > 0),
            pin_memory=True,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=(self.num_workers > 0),
            pin_memory=True,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=(self.num_workers > 0),
            pin_memory=True,
            shuffle=False,
        )


class Emg2PoseModule(pl.LightningModule):
    _POS_HEAD_STATE_KEYS = {
        "model.pos_head.proj.weight",
        "model.pos_head.proj.bias",
    }

    def __init__(
        self,
        network_conf: DictConfig,
        optimizer_conf: DictConfig,
        lr_scheduler_conf: DictConfig,
        provide_initial_pos: bool = False,
        initial_pos_dropout_prob: float = 0.0,
        loss_weights: dict[str, float] | None = None,
        tasks: Sequence[DictConfig] | None = None,
        joint_angle_norm: DictConfig | None = None,
        output_scale_schedule: DictConfig | None = None,
        parallel_tasks: bool = False,
        adaptive_low_pass_betas: Sequence[float] | None = None,
        adaptive_low_pass_freq: float = 50.0,
        use_tram: bool = False,
        use_domain_prediction: bool = False,
    ) -> None:

        super().__init__()
        self.save_hyperparameters()
        self.model: BasePoseModule = instantiate(network_conf, _convert_="all")
        self.loss_weights = loss_weights or {"mae": 1}
        self.joint_angle_norm = joint_angle_norm or {}
        if self.joint_angle_norm.get("enabled", False):
            self.model.enable_joint_angle_norm(True)

        self.tasks = self._build_tasks(
            tasks=tasks,
            provide_initial_pos=provide_initial_pos,
            initial_pos_dropout_prob=initial_pos_dropout_prob,
            loss_weights=self.loss_weights,
        )
        self.parallel_tasks = bool(parallel_tasks)
        self.adaptive_low_pass_betas = (
            tuple(float(beta) for beta in adaptive_low_pass_betas)
            if adaptive_low_pass_betas
            else tuple()
        )
        self.adaptive_low_pass_freq = float(adaptive_low_pass_freq)
        # Keep backward-compatible attributes for configs that assume a single task
        self.provide_initial_pos = self.tasks[0]["provide_initial_pos"]
        self.initial_pos_dropout_prob = self.tasks[0]["initial_pos_dropout_prob"]

        # TODO: add metrics to Hydra config instead
        self.metrics_list = get_default_metrics()
        self.output_scale_schedule = output_scale_schedule or {}
        if self.output_scale_schedule.get("enabled", False):
            self._apply_output_scale_schedule(self.current_epoch)
        self.use_tram = use_tram
        self.use_domain_prediction = use_domain_prediction

    def set_joint_angle_stats(
        self, mean: torch.Tensor | list[float], std: torch.Tensor | list[float]
    ) -> None:
        self.model.set_joint_angle_stats(mean, std)

    def _apply_output_scale_schedule(self, epoch: int, log: bool = True) -> None:
        if not self.output_scale_schedule.get("enabled", False):
            return
        start = float(self.output_scale_schedule.get("start_scale", 1.0))
        end = float(self.output_scale_schedule.get("end_scale", 0.1))
        warmup_epochs = int(self.output_scale_schedule.get("warmup_epochs", 10))
        if warmup_epochs <= 1:
            scale = end if epoch >= warmup_epochs else start
        elif epoch >= warmup_epochs:
            scale = end
        else:
            frac = epoch / float(warmup_epochs - 1)
            scale = start + (end - start) * frac
        self.model.set_output_scale(scale)
        if log:
            actual = self.model.get_output_scale()
            if actual is not None:
                self.log(
                    "output_scale",
                    actual,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

    def on_fit_start(self) -> None:
        self._apply_output_scale_schedule(self.current_epoch, log=False)

    def on_train_epoch_start(self) -> None:
        self._apply_output_scale_schedule(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        self._apply_output_scale_schedule(self.current_epoch)

    def on_test_start(self) -> None:
        self._apply_output_scale_schedule(self.current_epoch)

    def _build_tasks(
        self,
        tasks: Sequence[DictConfig] | None,
        provide_initial_pos: bool,
        initial_pos_dropout_prob: float,
        loss_weights: dict[str, float],
    ) -> list[dict[str, Any]]:
        if not tasks:
            return [
                {
                    "name": "default",
                    "provide_initial_pos": provide_initial_pos,
                    "initial_pos_dropout_prob": initial_pos_dropout_prob,
                    "reset_decoder_state": False,
                    "constant_prev_state": False,
                    "ablate_feedback": False,
                    "task_weight": 1.0,
                    "loss_weights": loss_weights,
                }
            ]

        normalized: list[dict[str, Any]] = []
        for idx, task in enumerate(tasks):
            task_conf = OmegaConf.to_container(task, resolve=True)
            if not isinstance(task_conf, Mapping):
                raise TypeError("Each task entry must be a mapping configuration.")
            name = task_conf.get("name") or f"task{idx}"
            task_loss_weights = task_conf.get("loss_weights")
            if task_loss_weights is None:
                task_loss_weights = loss_weights
            normalized.append(
                {
                    "name": name,
                    "provide_initial_pos": task_conf.get(
                        "provide_initial_pos", provide_initial_pos
                    ),
                    "initial_pos_dropout_prob": task_conf.get(
                        "initial_pos_dropout_prob", initial_pos_dropout_prob
                    ),
                    "reset_decoder_state": task_conf.get("reset_decoder_state", False),
                    "constant_prev_state": task_conf.get("constant_prev_state", False),
                    "ablate_feedback": task_conf.get("ablate_feedback", False),
                    "task_weight": float(task_conf.get("task_weight", 1.0)),
                    "loss_weights": dict(task_loss_weights),
                    "pos_for_first_t": bool(task_conf.get("pos_for_first_t", False)),
                    "num_position_steps": int(task_conf.get("num_position_steps", 0)),
                    "skip_train": task_conf.get("skip_train", False),
                }
            )

        return normalized

    def _resolve_task(self, task: Mapping[str, Any] | str | None) -> Mapping[str, Any]:
        if task is None:
            return self.tasks[0]
        if isinstance(task, Mapping):
            return task
        for task_conf in self.tasks:
            if task_conf["name"] == task:
                return task_conf
        raise KeyError(f"Unknown task '{task}'. Available: {[t['name'] for t in self.tasks]}")

    def _requires_pos_head(self) -> bool:
        if not bool(getattr(self.model, "predict_vel", False)):
            return False
        return any(bool(task.get("pos_for_first_t", False)) for task in self.tasks)

    def _filter_compatible_pos_head_keys(
        self,
        missing_keys: list[str],
        unexpected_keys: list[str],
    ) -> tuple[list[str], list[str]]:
        # Legacy velocity checkpoints may not include pos_head params. We allow that
        # only when pos_for_first_t is not required by the configured tasks.
        if self._requires_pos_head():
            return missing_keys, unexpected_keys

        missing = [k for k in missing_keys if k not in self._POS_HEAD_STATE_KEYS]
        unexpected = [k for k in unexpected_keys if k not in self._POS_HEAD_STATE_KEYS]
        return missing, unexpected

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):
        incompatible = super().load_state_dict(state_dict, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        missing, unexpected = self._filter_compatible_pos_head_keys(missing, unexpected)

        if strict and (missing or unexpected):
            lines = ["Error(s) in loading state_dict for Emg2PoseModule:"]
            if missing:
                missing_joined = ", ".join(f'"{k}"' for k in missing)
                lines.append(f"\tMissing key(s) in state_dict: {missing_joined}.")
            if unexpected:
                unexpected_joined = ", ".join(f'"{k}"' for k in unexpected)
                lines.append(f"\tUnexpected key(s) in state_dict: {unexpected_joined}.")
            raise RuntimeError("\n".join(lines))

        ignored = set(chain(incompatible.missing_keys, incompatible.unexpected_keys)) - set(
            chain(missing, unexpected)
        )
        if ignored:
            log.info(
                "Ignoring checkpoint compatibility keys: %s",
                ", ".join(sorted(ignored)),
            )

        return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        task: Mapping[str, Any] | str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        task_conf = self._resolve_task(task)
        return self.model.forward(
            batch,
            task_conf["provide_initial_pos"],
            task_conf["initial_pos_dropout_prob"],
            reset_decoder_state=task_conf.get("reset_decoder_state", False),
            constant_prev_state=task_conf.get("constant_prev_state", False),
            ablate_feedback=task_conf.get("ablate_feedback", False),
            task_name=task_conf.get("name"),
            pos_for_first_t=task_conf.get("pos_for_first_t", False),
            num_position_steps=task_conf.get("num_position_steps", 0),
            **kwargs,
        )

    def _format_stage(self, stage: str, task_name: str) -> str:
        if len(self.tasks) == 1 and task_name == "default":
            return stage
        return f"{stage}_{task_name}"

    def _format_beta_suffix(self, beta: float) -> str:
        beta_label = f"{float(beta):g}".replace("-", "m").replace(".", "p")
        return f"__beta_{beta_label}"

    def _append_suffix(
        self, metrics: Mapping[str, torch.Tensor], suffix: str
    ) -> dict[str, torch.Tensor]:
        if not suffix:
            return dict(metrics)
        return {f"{k}{suffix}": v for k, v in metrics.items()}

    def _step(
        self, batch: Mapping[str, torch.Tensor], stage: str, task: Mapping[str, Any]
    ) -> torch.Tensor:

        # Generate predictions
        task_batch = dict(batch)
        task_batch["no_ik_failure"] = self.update_ik_failure_mask(
            batch["no_ik_failure"], provide_initial_pos=task["provide_initial_pos"]
        )

        if stage == "test" and self.adaptive_low_pass_betas:
            preds_by_beta, targets, no_ik_failure, aux_data = self.model.forward_with_adaptive_low_pass(
                task_batch,
                betas=self.adaptive_low_pass_betas,
                freq=self.adaptive_low_pass_freq,
                provide_initial_pos=task["provide_initial_pos"],
                initial_pos_dropout_prob=task["initial_pos_dropout_prob"],
                reset_decoder_state=task.get("reset_decoder_state", False),
                constant_prev_state=task.get("constant_prev_state", False),
                ablate_feedback=task.get("ablate_feedback", False),
                task_name=task.get("name"),
                pos_for_first_t=task.get("pos_for_first_t", False),
                num_position_steps=task.get("num_position_steps", 0),
            )
            return self._log_metrics_and_loss_for_betas(
                preds_by_beta, targets, no_ik_failure, stage=stage, task=task
            )

        if stage == "train" and task.get("skip_train", False):
            preds, targets, no_ik_failure, aux_data = self.forward(task_batch, task, skip_computation=True)
        else:
            preds, targets, no_ik_failure, aux_data = self.forward(task_batch, task)
        return self._log_metrics_and_loss(preds, targets, no_ik_failure, stage=stage, task=task, aux_data=aux_data)

    def _log_metrics_and_loss(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        no_ik_failure: torch.Tensor,
        stage: str,
        task: Mapping[str, Any],
        suffix: str = "",
        aux_data: dict | None = None,
    ) -> torch.Tensor:
        stage_name = self._format_stage(stage, task["name"])
        batch_size = int(preds.shape[0])
        base_metrics = {}

        # TODO: accommodate TRAM split.
        # print(f'{self.use_tram = }, {stage = }')
        if self.use_tram and stage == "train":
            preds, tram_preds = preds.chunk(2, dim=1)
            for metric in self.metrics_list:
                base_metrics.update(metric(tram_preds, targets, no_ik_failure, stage_name))
            base_metrics = self._append_suffix(base_metrics, suffix="_tram")
        if self.use_domain_prediction:
            aux_data = {} if aux_data is None else aux_data
            domain_predictions = aux_data.get('domain_predictions', None)
            domain_labels = aux_data.get('domain_labels', None)
            if isinstance(domain_predictions, torch.Tensor) and isinstance(domain_labels, torch.Tensor):
                domain_loss = torch.nn.functional.cross_entropy(domain_predictions, domain_labels)
            else:
                domain_loss = torch.tensor(0.0, device=preds.device)
            base_metrics[f'{stage_name}_domain_loss'] = domain_loss

        # Compute metrics
        for metric in self.metrics_list:
            base_metrics.update(metric(preds, targets, no_ik_failure, stage_name))

        if self.use_tram and stage != "train":
            base_metrics.update(self._append_suffix(base_metrics, suffix="_tram"))
        
        metrics = self._append_suffix(base_metrics, suffix=suffix)
        self.log_dict(metrics, sync_dist=True, batch_size=batch_size)
        motion_sums = self._append_suffix(
            self._compute_motion_sums(preds, targets, no_ik_failure, stage_name),
            suffix=suffix,
        )
        for key, value in motion_sums.items():
            self.log(
                key,
                value,
                sync_dist=True,
                reduce_fx="sum",
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

        # Compute loss
        loss = 0.0
        for loss_name, weight in task["loss_weights"].items():
            metric_key = f"{stage_name}_{loss_name}{suffix}"
            if metric_key not in metrics:
                raise KeyError(
                    f"Metric '{metric_key}' not found for loss computation."
                )
            loss += metrics[metric_key] * weight
        self.log(f"{stage_name}_loss{suffix}", loss, sync_dist=True, batch_size=batch_size)

        return loss

    def _log_metrics_and_loss_for_betas(
        self,
        preds_by_beta: torch.Tensor,
        targets: torch.Tensor,
        no_ik_failure: torch.Tensor,
        stage: str,
        task: Mapping[str, Any],
    ) -> torch.Tensor:
        losses = []
        for idx, beta in enumerate(self.adaptive_low_pass_betas):
            suffix = self._format_beta_suffix(beta)
            loss = self._log_metrics_and_loss(
                preds_by_beta[idx],
                targets,
                no_ik_failure,
                stage=stage,
                task=task,
                suffix=suffix,
            )
            losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=targets.device)
        return torch.stack(losses).mean()

    def _stack_batch_for_tasks(
        self, batch: Mapping[str, torch.Tensor], num_tasks: int
    ) -> dict[str, torch.Tensor]:
        stacked: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if not torch.is_tensor(value):
                if isinstance(value, (list, tuple)):
                    stacked[key] = list(value) * num_tasks
                else:
                    stacked[key] = value
                continue
            repeat_shape = (num_tasks,) + (1,) * (value.ndim - 1)
            stacked[key] = value.repeat(repeat_shape)
        return stacked

    def _build_task_tensor(
        self,
        batch_size: int,
        device: torch.device,
        values: list[Any],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.cat(
            [torch.full((batch_size,), v, device=device, dtype=dtype) for v in values],
            dim=0,
        )

    def _step_parallel(
        self, batch: Mapping[str, torch.Tensor], stage: str
    ) -> torch.Tensor:
        if len(self.tasks) <= 1:
            return self._step(batch, stage=stage, task=self.tasks[0])

        batch_size = batch["emg"].shape[0]
        device = batch["emg"].device
        num_tasks = len(self.tasks)

        stacked_batch = self._stack_batch_for_tasks(batch, num_tasks)
        provide_initial = self._build_task_tensor(
            batch_size,
            device,
            [task["provide_initial_pos"] for task in self.tasks],
            dtype=torch.bool,
        )
        init_dropout = self._build_task_tensor(
            batch_size,
            device,
            [task["initial_pos_dropout_prob"] for task in self.tasks],
            dtype=torch.float32,
        )
        reset_decoder = self._build_task_tensor(
            batch_size,
            device,
            [task.get("reset_decoder_state", False) for task in self.tasks],
            dtype=torch.bool,
        )
        constant_prev = self._build_task_tensor(
            batch_size,
            device,
            [task.get("constant_prev_state", False) for task in self.tasks],
            dtype=torch.bool,
        )
        ablate_feedback = self._build_task_tensor(
            batch_size,
            device,
            [task.get("ablate_feedback", False) for task in self.tasks],
            dtype=torch.bool,
        )
        pos_for_first = self._build_task_tensor(
            batch_size,
            device,
            [task.get("pos_for_first_t", False) for task in self.tasks],
            dtype=torch.bool,
        )
        num_position_steps = self._build_task_tensor(
            batch_size,
            device,
            [task.get("num_position_steps", 0) for task in self.tasks],
            dtype=torch.int64,
        )

        stacked_batch["no_ik_failure"] = self.update_ik_failure_mask(
            stacked_batch["no_ik_failure"], provide_initial_pos=provide_initial
        )
        losses = []
        if stage == "test" and self.adaptive_low_pass_betas:
            preds_all, targets_all, mask_all, aux_data = self.model.forward_with_adaptive_low_pass(
                stacked_batch,
                betas=self.adaptive_low_pass_betas,
                freq=self.adaptive_low_pass_freq,
                provide_initial_pos=provide_initial,
                initial_pos_dropout_prob=init_dropout,
                reset_decoder_state=reset_decoder,
                constant_prev_state=constant_prev,
                ablate_feedback=ablate_feedback,
                pos_for_first_t=pos_for_first,
                num_position_steps=num_position_steps,
            )
            targets_by_task = targets_all.chunk(num_tasks, dim=0)
            masks_by_task = mask_all.chunk(num_tasks, dim=0)

            for task_idx, (task, targets, mask) in enumerate(
                zip(self.tasks, targets_by_task, masks_by_task)
            ):
                sl = slice(task_idx * batch_size, (task_idx + 1) * batch_size)
                preds_by_beta = preds_all[:, sl, :, :]
                loss = self._log_metrics_and_loss_for_betas(
                    preds_by_beta, targets, mask, stage=stage, task=task
                )
                losses.append((task["task_weight"], loss))
        else:
            preds_all, targets_all, mask_all, aux_data = self.model.forward(
                stacked_batch,
                provide_initial,
                init_dropout,
                reset_decoder_state=reset_decoder,
                constant_prev_state=constant_prev,
                ablate_feedback=ablate_feedback,
                pos_for_first_t=pos_for_first,
                num_position_steps=num_position_steps,
            )

            preds_by_task = preds_all.chunk(num_tasks, dim=0)
            targets_by_task = targets_all.chunk(num_tasks, dim=0)
            masks_by_task = mask_all.chunk(num_tasks, dim=0)

            for task, preds, targets, mask in zip(
                self.tasks, preds_by_task, targets_by_task, masks_by_task
            ):
                loss = self._log_metrics_and_loss(
                    preds, targets, mask, stage=stage, task=task
                )
                losses.append((task["task_weight"], loss))

        total_loss = sum(w * loss for w, loss in losses)
        if len(losses) > 1:
            self.log(f"{stage}_total_loss", total_loss, sync_dist=True)
        return total_loss

    def _compute_motion_sums(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        stage_name: str,
    ) -> dict[str, torch.Tensor]:
        """Sum toward/away motion amounts across batch, joints, and time."""
        if preds.shape[-1] < 2:
            zero = preds.sum() * 0.0
            return {
                f"{stage_name}_toward_sum": zero,
                f"{stage_name}_away_sum": zero,
            }

        prev = preds[..., :-1]
        curr = preds[..., 1:]
        target = targets[..., 1:]

        move = (curr - prev).abs()
        dist_prev = (target - prev).abs()
        dist_curr = (target - curr).abs()

        between = (target - prev) * (target - curr) <= 0
        improve = dist_curr < dist_prev

        toward = torch.where(between, dist_prev, torch.where(improve, move, move * 0.0))
        away = torch.where(between, dist_curr, torch.where(improve, move * 0.0, move))

        mask_pair = mask[:, 1:] & mask[:, :-1]
        mask_pair = mask_pair[:, None, :].expand_as(toward)
        toward_sum = toward[mask_pair].sum()
        away_sum = away[mask_pair].sum()

        return {
            f"{stage_name}_toward_sum": toward_sum,
            f"{stage_name}_away_sum": away_sum,
        }

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        if self.parallel_tasks:
            return self._step_parallel(batch, stage="train")
        losses = [
            (task["task_weight"], self._step(batch, stage="train", task=task))
            for task in self.tasks
        ]
        total_loss = sum(w * loss for w, loss in losses)
        if len(losses) > 1:
            batch_size = len(batch["emg"])
            self.log("train_total_loss", total_loss, sync_dist=True, batch_size=batch_size)
        return total_loss

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        if self.parallel_tasks:
            return self._step_parallel(batch, stage="val")
        losses = [
            (task["task_weight"], self._step(batch, stage="val", task=task))
            for task in self.tasks
        ]
        total_loss = sum(w * loss for w, loss in losses)
        if len(losses) > 1:
            batch_size = len(batch["emg"])
            self.log("val_total_loss", total_loss, sync_dist=True, batch_size=batch_size)
        return total_loss

    def test_step(
        self, batch, batch_idx, dataloader_idx: int | None = None
    ) -> torch.Tensor:
        if self.parallel_tasks:
            return self._step_parallel(batch, stage="test")
        losses = [
            (task["task_weight"], self._step(batch, stage="test", task=task))
            for task in self.tasks
        ]
        total_loss = sum(w * loss for w, loss in losses)
        if len(losses) > 1:
            batch_size = len(batch["emg"])
            self.log("test_total_loss", total_loss, sync_dist=True, batch_size=batch_size)
        return total_loss

    def configure_optimizers(self):
        optimizer_conf = OmegaConf.to_container(
            self.hparams.optimizer_conf, resolve=True
        )
        exclude_layer_norm = optimizer_conf.pop(
            "exclude_layer_norm_from_weight_decay", False
        )
        layer_norm_weight_decay = optimizer_conf.pop(
            "layer_norm_weight_decay", 0.0
        )

        params: Mapping[str, torch.Tensor] | list[dict[str, object]]
        if exclude_layer_norm:
            params = self._layer_norm_param_groups(
                weight_decay=optimizer_conf.get("weight_decay", 0.0),
                layer_norm_weight_decay=layer_norm_weight_decay,
            )
        else:
            params = self.parameters()

        return utils.instantiate_optimizer_and_scheduler(
            params,
            optimizer_config=optimizer_conf,
            lr_scheduler_config=self.hparams.lr_scheduler_conf,
        )

    def _layer_norm_param_groups(
        self,
        weight_decay: float,
        layer_norm_weight_decay: float = 0.0,
    ) -> list[dict[str, object]]:
        """Split parameters so LayerNorm weights/biases skip weight decay."""
        layer_norm_param_names = self._collect_layer_norm_param_names()
        decay_params: list[torch.nn.Parameter] = []
        ln_params: list[torch.nn.Parameter] = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name in layer_norm_param_names:
                ln_params.append(param)
            else:
                decay_params.append(param)

        param_groups: list[dict[str, object]] = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": weight_decay})
        if ln_params:
            param_groups.append(
                {"params": ln_params, "weight_decay": layer_norm_weight_decay}
            )
        return param_groups

    def _collect_layer_norm_param_names(self) -> set[str]:
        names: set[str] = set()
        for module_name, module in self.named_modules():
            if isinstance(module, (nn.LayerNorm, UserMap)):
                for param_name, _ in module.named_parameters(recurse=False):
                    full_name = f"{module_name}.{param_name}" if module_name else param_name
                    names.add(full_name)
        return names

    def update_ik_failure_mask(
        self,
        no_ik_failure: torch.Tensor,
        provide_initial_pos: bool | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update the mask to only include samples where there are no ik failures."""

        # Mask out samples where the initial position is zero, because state
        # initialization doesn't work under these conditions. Note that the initial
        # position is the left_context'th sample, not the 0th sample.
        mask = no_ik_failure.clone()

        use_initial_pos = (
            self.provide_initial_pos if provide_initial_pos is None else provide_initial_pos
        )
        if isinstance(use_initial_pos, torch.Tensor):
            provide_mask = use_initial_pos.to(device=mask.device, dtype=torch.bool)
            if provide_mask.ndim == 0:
                provide_mask = provide_mask.expand(mask.shape[0])
            left_ok = mask[:, self.model.left_context]
            mask[provide_mask & ~left_ok] = False
        elif use_initial_pos:
            mask[~mask[:, self.model.left_context]] = False

        if mask.sum() == 0:
            log.warning("All samples masked out due to missing initial state!")

        return mask
