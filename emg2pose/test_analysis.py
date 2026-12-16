# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
from dataclasses import dataclass

import hydra
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from emg2pose.data import WindowedEmgDataset
from emg2pose.train import make_lightning_module
from emg2pose.transforms import Compose

DEFAULT_DATA_DIR = "/emg2pose_data/"


@dataclass
class EMG2PoseEvaluation:
    """
    Run offline evaluation for a trained emg2pose model.

    Metrics are computed for each combination of conditions, e.g. for each
    (generalization, user) or each (generalization, user, stage).
    """

    config: DictConfig
    checkpoint: str
    conditions: list[str]
    aggregate_over: str | None = "user"
    window_length: int = 10_000
    split: str = "test"
    skip_ik_failures: bool = True
    batch_size: int = 32
    adaptive_low_pass_betas: list[float] | None = None
    adaptive_low_pass_freq: float = 50.0
    generalization: str | None = None

    def __post_init__(self):
        self.data_dir = self.config.data_location
        self.df = self.get_corpus_df()
        if self.aggregate_over and self.aggregate_over not in self.conditions:
            raise ValueError(
                f"aggregate_over='{self.aggregate_over}' must be one of {self.conditions}"
            )
        self.groupby = self.df.groupby(self.conditions)
        self.module = self.get_module()
        self.dataloaders = self.get_dataloaders()


    def get_corpus_df(self):
        metadata_file = os.path.join(self.data_dir, "metadata.csv")
        df = pd.read_csv(metadata_file).query(f"split=='{self.split}'")
        if self.generalization is not None:
            df = pd.read_csv(metadata_file).query(f"generalization=='{self.generalization}'")

        # Optionally subsample corpus for testing purposes
        corpus_subsample = self.config.get("corpus_subsample", 1)
        if corpus_subsample < 1:
            print(f"Subsampling corpus by {corpus_subsample}")
            df = df.sample(frac=corpus_subsample, random_state=0)

        return df

    def get_module(self):
        module = make_lightning_module(self.config)
        module = module.__class__.load_from_checkpoint(
            checkpoint_path=self.config.checkpoint,
            network_conf=self.config.pose_module,
            optimizer_conf=self.config.optimizer,
            lr_scheduler_conf=self.config.lr_scheduler,
            provide_initial_pos=self.config.provide_initial_pos,
            initial_pos_dropout_prob=self.config.get("initial_pos_dropout_prob", 0.0),
            loss_weights=self.config.loss_weights,
            tasks=self.config.get("tasks"),
            joint_angle_norm=self.config.get("joint_angle_norm"),
            output_scale_schedule=self.config.get("output_scale_schedule"),
            adaptive_low_pass_betas=self.adaptive_low_pass_betas,
            adaptive_low_pass_freq=self.adaptive_low_pass_freq,
        )
        module.eval()
        return module

    def get_dataloaders(self) -> list[DataLoader]:
        """
        Get list of dataloaders, each corresponding to a single groupby condition
        (e.g., [user, stage]).
        """

        transforms = Compose(
            instantiate(self.config.transforms[self.split], _convert_="all")
        )
        context_length = (
            self.module.model.left_context + self.module.model.right_context
        )
        effective_window_length = self.window_length + context_length
        stride = self.window_length

        print("Creating dataloaders for each condition.")
        dataloaders = []
        for _, df_ in tqdm(self.groupby):
            dataset: ConcatDataset = ConcatDataset(
                [
                    WindowedEmgDataset(
                        os.path.join(self.data_dir, hdf5_path),
                        transform=transforms,
                        window_length=effective_window_length,
                        stride=stride,
                        jitter=False,
                        skip_ik_failures=self.skip_ik_failures,
                    )
                    for hdf5_path in df_.filename + ".hdf5"
                ]
            )
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
            dataloaders.append(dataloader)

        return dataloaders

    def create_results_df(self, results: list[dict[str, float]]):
        """Convert results list to a dataframe with all condition information."""
        records = []
        for (vals, _), result in zip(self.groupby, results):
            record = dict(zip(self.conditions, vals))
            result = {k.split("/")[0]: v for k, v in result.items()}
            record.update(result)
            records.append(record)
        return pd.DataFrame(records)

    def summarize_results(self, results_df: pd.DataFrame) -> pd.DataFrame | None:
        """Aggregate metrics (mean/std) across the requested dimension."""
        if not self.aggregate_over or results_df.empty:
            return None

        metric_cols = [col for col in results_df.columns if col not in self.conditions]
        if not metric_cols:
            return None

        group_keys = [c for c in self.conditions if c != self.aggregate_over]

        if group_keys:
            summary_df = (
                results_df.groupby(group_keys, dropna=False)[metric_cols]
                .agg(["mean", "std"])
                .reset_index()
            )
        else:
            summary_df = results_df[metric_cols].agg(["mean", "std"]).T.reset_index()
            summary_df = summary_df.rename(columns={"index": "metric"})

        summary_df.columns = [
            col if isinstance(col, str) else f"{col[0]}_{col[1]}".strip("_")
            for col in summary_df.columns
        ]

        return summary_df

    def add_motion_metrics(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Compute motion-economy ratios from logged toward/away sums."""
        if results_df.empty:
            return results_df

        results_df = results_df.copy()
        toward_cols = [col for col in results_df.columns if "_toward_sum" in col]
        drop_cols: list[str] = []

        for toward_col in toward_cols:
            match = re.match(r"^(?P<prefix>.*)_toward_sum(?P<suffix>.*)$", toward_col)
            if match is None:
                continue
            prefix = match.group("prefix")
            suffix = match.group("suffix")
            away_col = f"{prefix}_away_sum{suffix}"
            if away_col not in results_df.columns:
                continue

            denom = results_df[toward_col] + results_df[away_col]
            denom_nonzero = denom != 0

            results_df[f"{prefix}_toward_fraction{suffix}"] = np.where(
                denom_nonzero, results_df[toward_col] / denom, 0.0
            )
            results_df[f"{prefix}_away_fraction{suffix}"] = np.where(
                denom_nonzero, results_df[away_col] / denom, 0.0
            )
            results_df[f"{prefix}_net_economy{suffix}"] = np.where(
                denom_nonzero,
                (results_df[toward_col] - results_df[away_col]) / denom,
                0.0,
            )

            drop_cols.extend([toward_col, away_col])

        if drop_cols:
            results_df = results_df.drop(columns=drop_cols)

        return results_df

    def evaluate(self) -> pd.DataFrame:
        """Run analysis for split."""
        trainer = pl.Trainer(**self.config.trainer)
        results = trainer.test(self.module, dataloaders=self.dataloaders, verbose=True)
        results_df = self.create_results_df(results)
        return results_df


@hydra.main(config_path="../config", config_name="base", version_base="1.1")
def cli(config: DictConfig):
    evaluation = EMG2PoseEvaluation(
        config=config,
        checkpoint=config.checkpoint,
        conditions=["generalization", "user"],
        window_length=10_000,
        split="test",
        skip_ik_failures=True,
    )
    results_df = evaluation.evaluate()
    results_df = evaluation.add_motion_metrics(results_df)
    summary_df = evaluation.summarize_results(results_df)

    # Save results to a csv in the logs folder
    results_filename = os.path.join(os.getcwd(), "results.csv")
    print(f"Saving results to {results_filename}")
    results_df.to_csv(results_filename, index=False)

    if summary_df is not None:
        summary_filename = os.path.join(os.getcwd(), "results_summary.csv")
        print(f"Saving aggregated summary (mean/std) to {summary_filename}")
        summary_df.to_csv(summary_filename, index=False)
        print("Aggregated statistics:")
        print(summary_df.to_string(index=False))

    stage_evaluation = EMG2PoseEvaluation(
        config=config,
        checkpoint=config.checkpoint,
        conditions=["generalization", "user", "stage"],
        window_length=10_000,
        split="test",
        skip_ik_failures=True,
    )
    stage_results_df = stage_evaluation.evaluate()
    stage_results_df = stage_evaluation.add_motion_metrics(stage_results_df)
    stage_summary_df = stage_evaluation.summarize_results(stage_results_df)

    stage_results_filename = os.path.join(os.getcwd(), "results_stage.csv")
    print(f"Saving stage-level results to {stage_results_filename}")
    stage_results_df.to_csv(stage_results_filename, index=False)

    if stage_summary_df is not None:
        stage_summary_filename = os.path.join(
            os.getcwd(), "results_stage_summary.csv"
        )
        print(
            "Saving stage-level aggregated summary (mean/std) to "
            f"{stage_summary_filename}"
        )
        stage_summary_df.to_csv(stage_summary_filename, index=False)
        print("Stage-level aggregated statistics:")
        print(stage_summary_df.to_string(index=False))


if __name__ == "__main__":
    cli()
