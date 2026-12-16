# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import logging
import pprint
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import hydra
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from emg2pose import transforms, utils
from emg2pose.lightning import Emg2PoseModule
from emg2pose.transforms import Transform

log = logging.getLogger(__name__)

# Enable Tensor Core-friendly matmul precision when available (e.g., RTX 4090).
torch.set_float32_matmul_precision("medium")


def make_data_module(config: DictConfig):
    """Create datamodule from experiment config."""

    # Dataset session paths
    def _full_paths(root: str, dataset: ListConfig) -> list[Path]:
        sessions = dataset
        return [
            Path(root).expanduser().joinpath(f"{session}.hdf5") for session in sessions
        ]

    splits = instantiate(config.data_split)
    train_sessions = _full_paths(config.data_location, splits["train"])
    val_sessions = _full_paths(config.data_location, splits["val"])
    test_sessions = _full_paths(config.data_location, splits["test"])

    datamodule = instantiate(
        config.datamodule,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_sessions=train_sessions,
        val_sessions=val_sessions,
        test_sessions=test_sessions,
        skip_ik_failures=config.datamodule.get("skip_ik_failures", False),
        normalize_per_session=config.datamodule.get("normalize_per_session", False),
        session_stats_path=config.datamodule.get("session_stats_path"),
    )

    # Instantiate transforms
    def _build_transform(configs: Sequence[DictConfig]) -> Transform[Any, Any]:
        return transforms.Compose([instantiate(cfg) for cfg in configs])

    datamodule.train_transforms = _build_transform(config.transforms.train)
    datamodule.val_transforms = _build_transform(config.transforms.val)
    datamodule.test_transforms = _build_transform(config.transforms.test)

    return datamodule


def make_lightning_module(config: DictConfig):
    """Create lightning module from experiment config."""
    return Emg2PoseModule(
        network_conf=config.pose_module,
        optimizer_conf=config.optimizer,
        lr_scheduler_conf=config.lr_scheduler,
        provide_initial_pos=config.provide_initial_pos,
        initial_pos_dropout_prob=config.get("initial_pos_dropout_prob", 0.0),
        loss_weights=config.loss_weights,
        tasks=config.get("tasks"),
        joint_angle_norm=config.get("joint_angle_norm"),
        output_scale_schedule=config.get("output_scale_schedule"),
        parallel_tasks=config.get("parallel_tasks", False),
        adaptive_low_pass_betas=config.get("adaptive_low_pass_betas"),
        adaptive_low_pass_freq=config.get("adaptive_low_pass_freq", 50.0),
        **config.get("lightning_module", {}),
    )


def train(
    config: DictConfig,
    extra_callbacks: Sequence[Callable] | None = None,
):
    log.info(f"\nConfig:\n{OmegaConf.to_yaml(config)}")

    # Seed for determinism. This seeds torch, numpy and python random modules
    # taking global rank into account (for multi-process distributed setting).
    # Additionally, this auto-adds a worker_init_fn to train_dataloader that
    # initializes the seed taking worker_id into account per dataloading worker
    # (see `pl_worker_init_fn()`).
    pl.seed_everything(config.seed, workers=True)

    log.info(f"Instantiating LightningModule {Emg2PoseModule}")
    module = make_lightning_module(config)
    log.info(f'{module.model = }')

    log.info(f"Instantiating LightningDataModule {config.datamodule}")
    datamodule = make_data_module(config)
    if config.get("joint_angle_norm", {}).get("enabled", False):
        skip_ik = config.joint_angle_norm.get("skip_ik_failures", True)
        mean, std = utils.compute_joint_angle_stats(
            datamodule.train_sessions, skip_ik_failures=skip_ik
        )
        module.set_joint_angle_stats(mean, std)

    # Instantiate callbacks
    callback_configs = config.get("callbacks", [])
    callbacks = [instantiate(cfg) for cfg in callback_configs]

    if extra_callbacks is not None:
        callbacks.extend(extra_callbacks)

    trainer = pl.Trainer(
        **config.trainer,
        callbacks=callbacks,
    )
    log.info(f'{trainer.log_dir = }')

    results = {}
    if config.train:
        ckpt_path = config.checkpoint

        # Train
        trainer.fit(module, datamodule, ckpt_path=ckpt_path)

        # Load the best checkpoint
        checkpoint_callbacks = [
            cb
            for cb in trainer.callbacks
            if isinstance(cb, pl.callbacks.ModelCheckpoint)
        ]
        if not checkpoint_callbacks:
            raise RuntimeError("No checkpoint callback found in trainer")

        primary_checkpoint = checkpoint_callbacks[0]
        best_checkpoint_path = primary_checkpoint.best_model_path
        module = module.__class__.load_from_checkpoint(
            best_checkpoint_path,
            network_conf=config.pose_module,
            optimizer_conf=config.optimizer,
            lr_scheduler_conf=config.lr_scheduler,
            provide_initial_pos=config.provide_initial_pos,
            initial_pos_dropout_prob=config.get("initial_pos_dropout_prob", 0.0),
            loss_weights=config.loss_weights,
            tasks=config.get("tasks"),
            parallel_tasks=config.get("parallel_tasks", False),
            adaptive_low_pass_betas=config.get("adaptive_low_pass_betas"),
            adaptive_low_pass_freq=config.get("adaptive_low_pass_freq", 50.0),
        )

        results["best_checkpoint"] = best_checkpoint_path
        if len(checkpoint_callbacks) > 1:
            results["best_checkpoints"] = {
                (cb.monitor or f"checkpoint_{idx}"): cb.best_model_path
                for idx, cb in enumerate(checkpoint_callbacks)
            }

    if config.eval:
        # If only evaluating a checkpoint, load it before running val/test.
        if not config.train and config.checkpoint is not None:
            module = module.__class__.load_from_checkpoint(
                config.checkpoint,
                network_conf=config.pose_module,
                optimizer_conf=config.optimizer,
                lr_scheduler_conf=config.lr_scheduler,
                provide_initial_pos=config.provide_initial_pos,
                initial_pos_dropout_prob=config.get("initial_pos_dropout_prob", 0.0),
                loss_weights=config.loss_weights,
                tasks=config.get("tasks"),
                joint_angle_norm=config.get("joint_angle_norm"),
                output_scale_schedule=config.get("output_scale_schedule"),
                parallel_tasks=config.get("parallel_tasks", False),
                adaptive_low_pass_betas=config.get("adaptive_low_pass_betas"),
                adaptive_low_pass_freq=config.get("adaptive_low_pass_freq", 50.0),
            )
            if config.get("joint_angle_norm", {}).get("enabled", False):
                if module.model.joint_angle_mean is None:
                    skip_ik = config.joint_angle_norm.get("skip_ik_failures", True)
                    mean, std = utils.compute_joint_angle_stats(
                        datamodule.train_sessions, skip_ik_failures=skip_ik
                    )
                    module.set_joint_angle_stats(mean, std)

        # Compute validation and test set metrics
        module.eval()
        val_metrics = trainer.validate(module, datamodule)
        test_metrics = trainer.test(module, datamodule)

        results["val_metrics"] = val_metrics
        results["test_metrics"] = test_metrics

    pprint.pprint(results, sort_dicts=False)


@hydra.main(config_path=".", config_name="base", version_base="1.1")
def cli(config: DictConfig):
    train(config)


if __name__ == "__main__":
    cli()
