# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import os
from collections.abc import KeysView
from dataclasses import InitVar, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

import h5py
import numpy as np
import torch

from emg2pose import transforms  # type: ignore
from emg2pose.session_ids import DEFAULT_SESSION_IDX, session_ids_map
from emg2pose.transforms import Transform
from emg2pose.user_ids import DEFAULT_USER_IDX, user_ids_map
from emg2pose.utils import get_contiguous_ones, get_ik_failures_mask, load_session_stats


class Side(Enum):
    LEFT = 0
    RIGHT = 1

@dataclass
class Emg2PoseSessionData:
    """A read-only interface to a single emg2pose session file stored in
    HDF5 format. Data loading will be faster if first preprocessed by posedecode.emg2pose.preprocess_emg2pose._process_session .

    ``self.timeseries`` is a `h5py.Dataset` instance with a compound data type
    as in a numpy structured array containing three fields - EMG data from the
    left and right wrists, and their corresponding timestamps.
    The sampling rate of EMG is 2kHz, each EMG device has 16 electrode
    channels, and the signal has been high-pass filtered. Therefore, the fields
    corresponding to left and right EMG are 2D arrays of shape ``(T, 16)`` each
    and ``timestamps`` is a 1D array of length ``T``.

    NOTE: Only the metadata and ground-truth are loaded into memory while the
    EMG data is accesssed directly from disk. When wrapping this interface
    within a PyTorch Dataset, use multiple dataloading workers to mask the
    disk seek and read latencies."""
    # Modify this class so that it can be pickled (for multiprocessing fork) by not keeping the h5py.File

    HDF5_GROUP: ClassVar[str] = "emg2pose"
    # valid_blocks key
    VALID_BLOCKS: ClassVar[str] = "valid_blocks"
    # timeseries keys
    TIMESERIES: ClassVar[str] = "timeseries"
    EMG: ClassVar[str] = "emg"
    JOINT_ANGLES: ClassVar[str] = "joint_angles"
    TIMESTAMPS: ClassVar[str] = "time"
    NO_IK_FAILURE: ClassVar[str] = "no_ik_failure"
    # metadata keys
    SESSION_NAME: ClassVar[str] = "session"
    SIDE: ClassVar[str] = "side"
    STAGE: ClassVar[str] = "stage"
    START_TIME: ClassVar[str] = "start"
    END_TIME: ClassVar[str] = "end"
    NUM_CHANNELS: ClassVar[str] = "num_channels"
    DATASET_NAME: ClassVar[str] = "dataset"
    USER: ClassVar[str] = "user"
    SAMPLE_RATE: ClassVar[str] = "sample_rate"

    hdf5_path: Path

    def __post_init__(self) -> None:
        with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
            emg2pose_group: h5py.Group = _file[self.HDF5_GROUP] # type: ignore
            if self.VALID_BLOCKS in emg2pose_group:
                self.valid_blocks: np.ndarray = emg2pose_group[self.VALID_BLOCKS][:].copy() # type: ignore # load valid_blocks into memory because it's small.

            timeseries: h5py.Dataset = emg2pose_group[self.TIMESERIES] # type: ignore
            self._has_no_ik_failure: bool = (self.NO_IK_FAILURE in emg2pose_group)
            if self._has_no_ik_failure:
                self._no_ik_failure = emg2pose_group[self.NO_IK_FAILURE][...].astype(bool).copy() # type: ignore

            assert timeseries.dtype.fields is not None
            assert self.EMG in timeseries.dtype.fields
            assert self.JOINT_ANGLES in timeseries.dtype.fields
            assert self.TIMESTAMPS in timeseries.dtype.fields
            
            # Load the metadata entirely into memory as it's rather small
            self.metadata: dict[str, Any] = {}
            for key, val in emg2pose_group.attrs.items():
                self.metadata[key] = val
            self._len = len(timeseries)
            self.fields: tuple[str, ...] = timeseries.dtype.names # must cast to list to enable pickling.

            del emg2pose_group, timeseries # likely not necessary due to function scope
    
    def get_timeseries(
            self,
            h5py_file: h5py.File,
        ):
        emg2pose_group: h5py.Group = h5py_file[self.HDF5_GROUP] # type: ignore
        timeseries: h5py.Dataset = emg2pose_group[self.TIMESERIES] # type: ignore

        return timeseries
    
    @property
    def timeseries(self):
        with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
            return self.get_timeseries(_file)[...] # Use brackets to materialize array.

    def __enter__(self) -> Emg2PoseSessionData:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, key: slice) -> np.ndarray:
        with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
            return self.get_timeseries(_file)[key].copy()

    def slice(self, start_t: float = -np.inf, end_t: float = np.inf) -> np.ndarray:
        """Load and return a contiguous slice of the timeseries windowed
        by the provided start and end timestamps.

        Args:
            start_t (float): The start time of the window to grab
                (in absolute unix time). Defaults to selecting from the
                beginning of the session. (default: ``-np.inf``).
            end_t (float): The end time of the window to grab
                (in absolute unix time). Defaults to selecting until the
                end of the session. (default: ``np.inf``)
        """
        start_idx, end_idx = self.timestamps.searchsorted([start_t, end_t])
        return self[start_idx:end_idx]

    @property
    def timestamps(self) -> np.ndarray:
        """EMG timestamps.

        NOTE: This reads the entire sequence of timesetamps from the underlying
        HDF5 file and therefore incurs disk latency. Avoid this in the critical
        path."""
        with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
            emg_timestamps = self.get_timeseries(_file)[self.TIMESTAMPS]
        assert (np.diff(emg_timestamps) >= 0).all(), "Not monotonic"
        return emg_timestamps

    @property
    def session_name(self) -> str:
        """Unique name of the session."""
        return self.metadata[self.SESSION_NAME]

    @property
    def user(self) -> str:
        """Unique ID of the user this session corresponds to."""
        return self.metadata[self.USER]

    @property
    def side(self) -> int:
        s = self.metadata[self.SIDE]
        match s:
            case "left":
                return Side.LEFT.value
            case "right":
                return Side.RIGHT.value
        raise ValueError # Don't use unknowns here.

    @property
    def no_ik_failure(self):
        if not hasattr(self, "_no_ik_failure"):
            with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
                timeseries = self.get_timeseries(_file)
                joint_angles = timeseries[self.JOINT_ANGLES].copy()
                # Must cast to bool for downstream operations.
                self._no_ik_failure = get_ik_failures_mask(joint_angles)
        return self._no_ik_failure

    def __str__(self) -> str:
        return f"{self.__class__.__name__} {self.session_name} ({len(self)} samples)"

    @property
    def emg_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel mean and std of raw EMG for the full session."""
        if not hasattr(self, "_emg_mean_std"):
            with h5py.File(os.path.abspath(self.hdf5_path), "r") as _file:
                timeseries = self.get_timeseries(_file)
                emg = np.asarray(timeseries[self.EMG])
            mean = emg.mean(axis=0)
            std = emg.std(axis=0)
            std = np.where(std < 1e-6, 1e-6, std)
            self._emg_mean_std = (mean, std)
        return self._emg_mean_std


@dataclass
class WindowedEmgDataset(torch.utils.data.Dataset):
    """A `torch.utils.data.Dataset` corresponding to an instance of
    `Emg2PoseSessionData` that iterates over EMG windows of configurable
    length and stride.

    Args:
        hdf5_path (str): Path to the session file in hdf5 format.
        window_length (int): Size of each window. Specify None for no windowing
            in which case this will be a dataset of length 1 containing the
            entire session. (default: ``None``)
        stride (int): Stride between consecutive windows. Specify None to set
            this to window_length, in which case there will be no overlap
            between consecutive windows. (default: ``window_length``)
        padding (tuple[int, int]): Left and right contextual padding for
            windows in terms of number of raw EMG samples.
        jitter (bool): If True, randomly jitter the offset of each window.
            Use this for training time variability. (default: ``False``)
        transform (Callable): A composed sequence of transforms that takes
            a window/slice of `Emg2PoseSessionData` in the form of a numpy
            structured array and returns a `torch.Tensor` instance.
            (default: ``emg2pose.transforms.ExtractToTensor()``)
        skip_ik_failures (bool): If True, produces only windows with no IK failures.
    """

    hdf5_path: Path
    window_length: InitVar[int | None] = 10_000
    stride: InitVar[int | None] = None
    padding: InitVar[tuple[int, int]] = (0, 0)
    jitter: bool = False
    transform: Transform[np.ndarray, torch.Tensor] = field(
        default_factory=transforms.ExtractToTensor
    )
    skip_ik_failures: bool = False
    normalize_per_session: bool = False
    session_stats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    def __post_init__(
        self,
        window_length: int | None,
        stride: int | None,
        padding: tuple[int, int],
    ) -> None:
        self.session_length = len(self.session)
        self.window_length = ( # type: ignore
            window_length if window_length is not None else self.session_length
        )
        self.stride = stride if stride is not None else self.window_length # type: ignore
        assert self.window_length > 0 and self.stride > 0 # type: ignore

        (self.left_padding, self.right_padding) = padding
        assert self.left_padding >= 0 and self.right_padding >= 0

        if window_length is None and self.skip_ik_failures:
            raise ValueError(
                "skip_ik_failures=True requires window_length to be specified."
            )

        # Precompute (start, end) windows based on skip_ik_failures setting
        self.windows: list[tuple[int, int]] = self.precompute_windows() # type: ignore

    def __len__(self) -> int:
        return int(self._get_all_block_len().sum())

    def _get_block_len(self, block: tuple[int, int]) -> int:
        """Get number of samples in a (start, end) time block, where start and end are in samples."""
        return (block[1] - block[0] - self.window_length) // self.stride + 1 # type: ignore
    
    def _get_all_block_len(self) -> np.ndarray:
        return ((self.blocks[:, 1] - self.blocks[:, 0] - self.window_length) // self.stride + 1) # type: ignore

    @property
    def session(self) -> Emg2PoseSessionData:
        if not hasattr(self, "_session"):
            self._session = Emg2PoseSessionData(self.hdf5_path)
        return self._session

    @property
    def blocks(self) -> np.ndarray:
        """List of (start, end) times to be included in the dataset."""

        if not hasattr(self, "_blocks"):

            # Include all time
            if not self.skip_ik_failures:
                self._blocks = np.array([(0, len(self.session))])

            # Include only time without IK failures
            else:
                if hasattr(self.session, 'valid_blocks'):
                    blocks = self.session.valid_blocks
                else:
                    blocks = get_contiguous_ones(self.session.no_ik_failure) # shape (M, 2)
                blocks = blocks[(blocks[:, 1] - blocks[:, 0]) > self.window_length, :] # type: ignore
                blocks[:, 1] -= 1
                self._blocks = blocks

        return self._blocks

    def precompute_windows(self) -> np.ndarray:
        """For each dataset idx, precompute the EMG start and times."""
        windows = []
        cumsum = np.cumsum(np.hstack([[0], self._get_all_block_len()]))

        block_idxs = np.searchsorted(cumsum, np.arange(len(self)), 'right') - 1
        start_idxs, end_idxs = self.blocks[block_idxs].T
        relative_idxs = np.arange(len(self)) - cumsum[block_idxs]
        windows = np.stack([start_idxs + relative_idxs * self.stride, end_idxs], axis=1) # type: ignore
        return windows 

    @property
    def user_idx(self) -> int:
        return user_ids_map.get(self.session.user, DEFAULT_USER_IDX)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:

        # Randomly jitter the window offset
        offset, end_idx = self.windows[idx]
        leftover = end_idx - (offset + self.window_length) # type: ignore
        if leftover < 0:
            raise IndexError(f"Index {idx} out of bounds, leftover {leftover}")
        if leftover > 0 and self.jitter:
            offset += np.random.randint(0, min(self.stride, leftover)) # type: ignore

        # Expand window to include contextual padding and fetch
        window_start = max(offset - self.left_padding, 0)
        window_end = offset + self.window_length + self.right_padding # type: ignore
        window = self.session[window_start:window_end]

        # Extract EMG tensor corresponding to the window
        emg = self.transform(window)
        assert torch.is_tensor(emg)
        if self.normalize_per_session:
            mean_std = None
            if self.session_stats and self.session.session_name in self.session_stats:
                mean_std = self.session_stats[self.session.session_name]
            else:
                mean_std = self.session.emg_mean_std
            mean, std = mean_std
            mean_t = torch.as_tensor(mean, device=emg.device, dtype=emg.dtype)
            std_t = torch.as_tensor(std, device=emg.device, dtype=emg.dtype)
            emg = (emg - mean_t) / std_t

        # Extract joint angle labels
        joint_angles = window[Emg2PoseSessionData.JOINT_ANGLES]
        joint_angles = torch.as_tensor(joint_angles)

        # Mask of samples without IK failures
        no_ik_failure = torch.as_tensor(
            self.session.no_ik_failure[window_start:window_end]
        )
        return {
            "emg": emg.T,  # CT
            "joint_angles": joint_angles.T,  # CT
            "no_ik_failure": no_ik_failure,  # T
            "window_start_idx": window_start,
            "window_end_idx": window_end,
            "session_name": self.session.session_name,
            "session_idx": int(session_ids_map.get(self.session.session_name, DEFAULT_SESSION_IDX)),
            "user": user_ids_map.get(self.session.user, DEFAULT_USER_IDX),
            "side": self.session.side,
        }
