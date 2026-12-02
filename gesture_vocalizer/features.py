"""Shared windowed feature extraction for training and live prediction."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    FINGER_NAMES,
    MAX_FRAME_GAP_SEC,
    MPU_AXES,
)
from .validation import ValidatedFrame

CHANNEL_NAMES: list[str] = [f"norm_{name}" for name in FINGER_NAMES] + list(MPU_AXES)


def frame_to_channels(frame: ValidatedFrame) -> list[float]:
    """Convert one ValidatedFrame into the 11 ordered feature channels."""
    return [
        *frame.norm_flex,
        frame.ax,
        frame.ay,
        frame.az,
        frame.gx,
        frame.gy,
        frame.gz,
    ]


def get_feature_names() -> list[str]:
    """Return ordered names of all windowed features."""
    names: list[str] = []
    for stat in ("mean", "std", "min", "max", "delta"):
        for ch in CHANNEL_NAMES:
            names.append(f"{ch}_{stat}")
    names.extend([
        "accel_mag_mean",
        "accel_mag_std",
        "gyro_mag_mean",
        "gyro_mag_std",
    ])
    return names


def extract_window_features(window: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Extract a 1D feature vector from a (window_size, 11) channel matrix."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(CHANNEL_NAMES):
        raise ValueError(
            f"Expected window shape (N, {len(CHANNEL_NAMES)}), got {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError("Cannot extract features from an empty window.")

    means = arr.mean(axis=0)
    stds = arr.std(axis=0)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    deltas = arr[-1] - arr[0]

    # Accel channels are indices 5..7, Gyro channels are indices 8..10
    accel_mag = np.linalg.norm(arr[:, 5:8], axis=1)
    gyro_mag = np.linalg.norm(arr[:, 8:11], axis=1)

    mag_feats = np.array(
        [
            accel_mag.mean(),
            accel_mag.std(),
            gyro_mag.mean(),
            gyro_mag.std(),
        ],
        dtype=np.float64,
    )

    return np.concatenate([means, stds, mins, maxs, deltas, mag_feats])


def build_windows_from_dataframe(
    df: pd.DataFrame,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    max_gap_sec: float = MAX_FRAME_GAP_SEC,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding-window feature matrix X and label array y from data.csv.

    Splits into contiguous segments whenever the label changes or timestamps jump
    by more than max_gap_sec so windows never straddle different recordings.
    """
    required_cols = ["timestamp", "label", *CHANNEL_NAMES]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    if df.empty:
        return np.empty((0, len(get_feature_names())), dtype=np.float64), np.empty(
            (0,), dtype=object
        )

    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    labels = df["label"].astype(str).to_numpy()
    channels = df[CHANNEL_NAMES].to_numpy(dtype=np.float64)

    # Identify contiguous segment boundaries
    segment_starts = [0]
    for idx in range(1, len(df)):
        dt = timestamps[idx] - timestamps[idx - 1]
        if labels[idx] != labels[idx - 1] or dt > max_gap_sec or dt < 0:
            segment_starts.append(idx)
    segment_starts.append(len(df))

    X_rows: list[np.ndarray] = []
    y_rows: list[str] = []

    for seg_i in range(len(segment_starts) - 1):
        start = segment_starts[seg_i]
        end = segment_starts[seg_i + 1]
        seg_len = end - start
        if seg_len < window_size:
            continue

        seg_label = str(labels[start])
        seg_data = channels[start:end]
        for w_start in range(0, seg_len - window_size + 1, window_stride):
            win = seg_data[w_start : w_start + window_size]
            X_rows.append(extract_window_features(win))
            y_rows.append(seg_label)

    if not X_rows:
        return np.empty((0, len(get_feature_names())), dtype=np.float64), np.empty(
            (0,), dtype=object
        )

    return np.vstack(X_rows), np.asarray(y_rows, dtype=object)
