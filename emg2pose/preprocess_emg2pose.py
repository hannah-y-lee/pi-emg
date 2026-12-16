"""Process emg2pose data. Destination is modified in-place."""

import argparse
import ast
import multiprocessing as mp
import os
import pathlib
import shutil
from collections.abc import Sequence

import h5py
import numpy as np
import torch
import tqdm

from emg2pose.utils import get_contiguous_ones, get_ik_failures_mask


def retrieve_arr_from_h5py_file(
        h5py_file: h5py.File,
        subpath: tuple[str, ...],
    ) -> np.ndarray:
    """Retrieve an array from an h5py.File instancce at the corrsponding subpath, e.g. h5py_file['a']['b']['c'] when subpath = ('a', 'b', 'c'). Always copy.
    """
    obj = h5py_file
    for key in subpath:
        obj = obj[key] # type: ignore
    out: np.ndarray = obj.copy() # type: ignore
    return out.copy()

def _process_session_minimal(
        src_path: pathlib.Path,
        dest_path: pathlib.Path,
        device: (str | int | torch.device)='cpu',
    ) -> (dict[str, np.ndarray] | None):
    """Perform preprocessing on the emg2pose .hdf5 file at session_path.
    
    dest is modified in-place and should start as a copy of src.
    """
    with h5py.File(src_path, 'r') as src_f:
        ### The dataset f['emg2pose']['timeseries'] has dtype [('time', '<f8'), ('joint_angles', '<f4', (20,)), ('emg', '<f4', (16,))],
        ###   which must be assigned simultaneously to change the dataset.
        joint_angles: np.ndarray = src_f['emg2pose/timeseries']['joint_angles'] # type: ignore # shape (T, 20), where 20 is the number of joint angles.

        if 'emg2pose/valid_blocks' in src_f: # skip already processed files.
            return

    ik_failures_mask_np = get_ik_failures_mask(joint_angles) # shape (T,). True where there is no ik failure.
    non_ik_failures_blocks_np = get_contiguous_ones(ik_failures_mask_np)

    with h5py.File(src_path, 'r') as src_f, h5py.File(dest_path, 'w') as dest_f:
        for item in src_f['/']: # type: ignore
            src_f.copy(item, dest_f)
        del dest_f['emg2pose/timeseries'] # Delete now to allow reallocation
        
        timeseries_arr: np.ndarray = src_f['emg2pose/timeseries'][:] # type: ignore

        new_dtype = np.dtype([
            ('time', np.float64),
            ('joint_angles', np.float32, (20,)),
            ('emg', np.float32, (16,)),
        ], align=True) # Use align=True so that data fields, e.g. dset[start:end]['emg'] has a compatible stride. # This only happens because of the bool data type
        new_timeseries_arr = np.zeros((len(timeseries_arr),), dtype=new_dtype) # preallocation is faster than looping
        new_timeseries_arr['time'] = timeseries_arr['time']
        new_timeseries_arr['emg'] = timeseries_arr['emg']
        new_timeseries_arr['joint_angles'] = joint_angles
        
        try:
            dest_f.create_dataset('emg2pose/timeseries', data=new_timeseries_arr, dtype=new_dtype) # replace with new arr.
            dest_f.create_dataset('emg2pose/valid_blocks', data=non_ik_failures_blocks_np)
            dest_f.create_dataset('emg2pose/no_ik_failure', data=ik_failures_mask_np)
        except:  # noqa: E722
            print(f'Interrupted {src_path = }! Please restore this file.')
    return None

def process_sessions(
        session_path_pairs: Sequence[tuple[pathlib.Path, pathlib.Path]],
        device: (str | int)='cpu',
        show_progress: bool=False,
        minimal: bool=True,
    ) -> None:
    """Batching function for running _process_session such that we don't have to initialize cuda in each subprocess.

    See https://docs.pytorch.org/docs/stable/notes/multiprocessing.html -> poison fork <>< <>< <>< <><
    """
    device_obj: torch.device = torch.device(device)
    iterator = tqdm.tqdm(session_path_pairs) if show_progress else session_path_pairs
    for src_path, dest_path in iterator:
        _process_session_minimal(
            src_path=src_path,
            dest_path=dest_path,
            device=device_obj,
        )
    return

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', type=str)
    parser.add_argument('--dest_dir', type=str)
    parser.add_argument('--devices', type=str, default="['cpu']")
    parser.add_argument('--n_workers', type=int, default=1)
    parser.add_argument('--minimal', action='store_true')
    args = parser.parse_args()

    src_dir: pathlib.Path = pathlib.Path(os.path.expanduser(args.src_dir))
    dest_dir: pathlib.Path = pathlib.Path(os.path.expanduser(args.dest_dir))
    devices: list[int | str] = ast.literal_eval(args.devices)
    n_workers: int = args.n_workers
    path_pairs = [(src_dir / fname, dest_dir / fname) for fname in os.listdir(src_dir) if (src_dir / fname).suffix == '.hdf5']
    if not os.path.exists(dest_dir):
        os.mkdir(dest_dir)
    
    # Copy other files, e.g. metadata
    for fname in os.listdir(src_dir):
        if (src_dir / fname).suffix != '.hdf5':
            shutil.copyfile(src_dir / fname, dest_dir / fname)

    process_args = []
    for worker_idx in range(n_workers):
        worker_path_pairs = [path_pair for i, path_pair in enumerate(path_pairs) if i % n_workers == worker_idx]
        worker_device = devices[worker_idx % len(devices)] # delegate in round robin.
        process_args.append((worker_path_pairs, worker_device, worker_idx == 0, args.minimal)) # Only show progress for first worker to prevent conflicting tqdm bars.

    with mp.Pool(n_workers) as pool:
        pool.starmap(process_sessions, process_args)
