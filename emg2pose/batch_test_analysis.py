# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from emg2pose.test_analysis import EMG2PoseEvaluation

DEFAULT_WINDOW_LENGTH = 10_000
DEFAULT_SPLIT = "test"
DEFAULT_BATCH_SIZE = 32


def _force_full_torch_load():
    """Force torch.load(weights_only=False) for checkpoint compatibility."""
    orig_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _load


def _load_config(log_dir: Path):
    config_path = log_dir / "hydra_configs" / "config.yaml"
    if not config_path.exists():
        return None
    return OmegaConf.load(config_path)


def _find_latest_version_dir(log_dir: Path) -> Path | None:
    lightning_dir = log_dir / "lightning_logs"
    if not lightning_dir.exists():
        return None
    candidates = [p for p in lightning_dir.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _select_checkpoint(ckpt_dir: Path, task_name: str) -> Path | None:
    if not ckpt_dir.exists():
        return None
    pattern = f"{task_name}-*.ckpt"
    matches = sorted(ckpt_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    if matches:
        return matches[-1]
    return None


def _fallback_single_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    candidates = [
        p
        for p in ckpt_dir.glob("*.ckpt")
        if p.name != "last.ckpt" and p.is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _write_results(log_dir: Path, task_name: str, results_df: pd.DataFrame):
    results_path = log_dir / f"{task_name}_results.csv"
    results_df.to_csv(results_path, index=False)


def _write_summary(log_dir: Path, task_name: str, summary_df: pd.DataFrame | None):
    if summary_df is None:
        return
    summary_path = log_dir / f"{task_name}_results_summary.csv"
    summary_df.to_csv(summary_path, index=False)


def run_for_log_dir(
    log_dir: Path,
    split: str,
    window_length: int,
    batch_size: int,
    skip_ik_failures: bool,
    generalization: str | None = None,
):
    _force_full_torch_load()
    config = _load_config(log_dir)
    if config is None:
        print(f"[skip] Missing hydra config in {log_dir}")
        return
    if hasattr(config, "data_location") and config.data_location is not None:
        config.data_location = os.path.expanduser(str(config.data_location))

    version_dir = _find_latest_version_dir(log_dir)
    if version_dir is None:
        print(f"[skip] Missing lightning_logs in {log_dir}")
        return

    ckpt_dir = version_dir / "checkpoints"
    tasks = config.get("tasks") or []

    task_names = [task.get("name", f"task{idx}") for idx, task in enumerate(tasks)]
    if not task_names:
        task_names = ["default"]

    checkpoints: list[tuple[str, Path]] = []
    for task_name in task_names:
        ckpt = _select_checkpoint(ckpt_dir, task_name)
        if ckpt is not None:
            checkpoints.append((task_name, ckpt))

    if not checkpoints:
        fallback = _fallback_single_checkpoint(ckpt_dir)
        if fallback is None:
            print(f"[skip] No checkpoints found in {ckpt_dir}")
            return
        checkpoints = [(task_names[0], fallback)]

    for task_name, ckpt_path in checkpoints:
        if hasattr(config, "trainer") and config.trainer is not None:
            config.trainer.logger = False
            config.trainer.enable_checkpointing = False
        config.checkpoint = str(ckpt_path)
        evaluation = EMG2PoseEvaluation(
            config=config,
            checkpoint=str(ckpt_path),
            conditions=["generalization", "user"],
            window_length=window_length,
            split=split,
            skip_ik_failures=skip_ik_failures,
            batch_size=batch_size,
            generalization=generalization,
        )
        results_df = evaluation.evaluate()
        results_df = evaluation.add_motion_metrics(results_df)
        summary_df = evaluation.summarize_results(results_df)
        _write_results(log_dir, task_name, results_df)
        _write_summary(log_dir, task_name, summary_df)
        print(
            f"[ok] {log_dir} -> {task_name}: {task_name}_results.csv and {task_name}_results_summary.csv written"
        )

def find_log_dirs(
    root: Path | str,
) -> list[Path]:
    """Criteria:

    * the directory can be any child of root, or root itself.
    * contains hydra_configs as a child

    Returns:
        A list of all valid run directories
    """
    root = Path(root).expanduser().resolve()
    valid_dirs: list[Path] = []

    # Traverse root and all subdirectories
    for path in [root] + list(root.rglob("*")):
        if not path.is_dir():
            continue

        has_valid_child = any(
            child.is_dir() and child.name == 'hydra_configs'
            for child in path.iterdir()
        )

        if has_valid_child:
            valid_dirs.append(path)

    return valid_dirs

def main():
    parser = argparse.ArgumentParser(
        description="Run test_analysis across multiple log folders."
    )
    parser.add_argument("log_dirs", nargs="+", help="Log directories to analyze")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--window-length", type=int, default=DEFAULT_WINDOW_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--skip-ik-failures", action="store_true", default=True
    )
    parser.add_argument("--include-ik-failures", action="store_true")
    parser.add_argument("--generalization", type=str)

    args = parser.parse_args()
    skip_ik_failures = args.skip_ik_failures and not args.include_ik_failures

    for log_dir in args.log_dirs:
        for sub_log_dir in find_log_dirs(log_dir):
            print(f'Running for {sub_log_dir}')
            run_for_log_dir(
                Path(sub_log_dir).expanduser(),
                split=args.split,
                window_length=args.window_length,
                batch_size=args.batch_size,
                skip_ik_failures=skip_ik_failures,
                generalization=args.generalization,
            )


if __name__ == "__main__":
    main()
