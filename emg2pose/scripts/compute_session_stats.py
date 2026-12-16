import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


def accumulate_stats(hdf5_path: str, chunk_size: int = 200_000):
    """Compute sum, sumsq, count over EMG for a single file."""
    with h5py.File(hdf5_path, "r") as f:
        emg_ds = f["emg2pose"]["timeseries"]["emg"]
        total = emg_ds.shape[0]
        c = emg_ds.shape[1]
        s = np.zeros(c, dtype=np.float64)
        ss = np.zeros(c, dtype=np.float64)
        n = 0
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            arr = np.asarray(emg_ds[start:end])
            s += arr.sum(axis=0)
            ss += (arr ** 2).sum(axis=0)
            n += arr.shape[0]
    return s, ss, n


def combine_stats(stats_list):
    """Combine list of (sum, sumsq, count)."""
    s = sum(x[0] for x in stats_list)
    ss = sum(x[1] for x in stats_list)
    n = sum(x[2] for x in stats_list)
    mean = s / n
    var = ss / n - mean ** 2
    var = np.maximum(var, 1e-12)
    std = np.sqrt(var)
    std = np.where(std < 1e-6, 1e-6, std)
    return mean, std


def main():
    parser = argparse.ArgumentParser(description="Compute per-session EMG mean/std across files.")
    parser.add_argument("--metadata", required=True, help="Path to metadata.csv containing filename and session columns.")
    parser.add_argument("--data_root", required=True, help="Root directory containing HDF5 files referenced by metadata.")
    parser.add_argument("--output", required=True, help="Where to write session_stats.json.")
    parser.add_argument("--chunk_size", type=int, default=200_000, help="Chunk size for streaming through HDF5.")
    args = parser.parse_args()

    df = pd.read_csv(args.metadata)
    if "filename" not in df.columns or "session" not in df.columns:
        raise ValueError("metadata must contain 'filename' and 'session' columns")

    session_map = {}
    for session, group in df.groupby("session"):
        stats_list = []
        for fname in tqdm(group.filename, desc=f"Session {session}"):
            h5_path = os.path.join(args.data_root, f"{fname}.hdf5")
            stats_list.append(accumulate_stats(h5_path, chunk_size=args.chunk_size))
        mean, std = combine_stats(stats_list)
        session_map[session] = {"mean": mean.tolist(), "std": std.tolist()}

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(session_map, f)
    print(f"Wrote session stats for {len(session_map)} sessions to {args.output}")


if __name__ == "__main__":
    main()
