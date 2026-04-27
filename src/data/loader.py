"""Time series data loading and dataset construction.

Loads CSV-formatted time series, constructs sliding-window datasets,
and provides PyTorch DataLoader integration for training and evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def load_csv_series(
    path: str,
    value_cols: Optional[list[str]] = None,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Load a time series from a CSV file.

    Args:
        path: Path to the CSV file.
        value_cols: Column names to use as values. If None, uses all
            numeric columns except the timestamp.
        timestamp_col: Name of the timestamp column.

    Returns:
        DataFrame with timestamp index and value columns.
    """
    df = pd.read_csv(path)

    if timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.set_index(timestamp_col).sort_index()

    if value_cols is not None:
        df = df[value_cols]
    else:
        df = df.select_dtypes(include=[np.number])

    return df


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for time series.

    Creates overlapping windows of fixed length from a continuous time
    series. Each window is split into input (context) and target
    (forecast horizon) segments.

    Args:
        data: Numpy array of shape (total_len, num_channels).
        window_len: Total window length (context + horizon).
        horizon: Number of future steps to predict.
        stride: Step size between consecutive windows.
    """

    def __init__(
        self,
        data: np.ndarray,
        window_len: int = 608,
        horizon: int = 96,
        stride: int = 1,
    ) -> None:
        if data.ndim == 1:
            data = data[:, np.newaxis]

        self.data = torch.tensor(data, dtype=torch.float32)
        self.window_len = window_len
        self.horizon = horizon
        self.context_len = window_len - horizon
        self.stride = stride

        total = len(self.data) - window_len + 1
        self.num_windows = max(0, (total + stride - 1) // stride)

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a (context, target) pair.

        Args:
            idx: Window index.

        Returns:
            Tuple of context (context_len, channels) and target (horizon, channels).
        """
        start = idx * self.stride
        context = self.data[start : start + self.context_len]
        target = self.data[start + self.context_len : start + self.window_len]
        return context, target


class AnomalyDataset(Dataset):
    """Dataset for anomaly detection with optional labels.

    Each sample is a full window used for reconstruction-based scoring.

    Args:
        data: Numpy array of shape (total_len, num_channels).
        labels: Optional binary labels (1 = anomaly) of shape (total_len,).
        window_len: Length of each window.
        stride: Step size between windows.
    """

    def __init__(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        window_len: int = 512,
        stride: int = 1,
    ) -> None:
        if data.ndim == 1:
            data = data[:, np.newaxis]

        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = (
            torch.tensor(labels, dtype=torch.float32) if labels is not None else None
        )
        self.window_len = window_len
        self.stride = stride

        total = len(self.data) - window_len + 1
        self.num_windows = max(0, (total + stride - 1) // stride)

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a window and its label.

        Args:
            idx: Window index.

        Returns:
            Tuple of window (window_len, channels) and label (window_len,).
        """
        start = idx * self.stride
        window = self.data[start : start + self.window_len]

        if self.labels is not None:
            label = self.labels[start : start + self.window_len]
        else:
            label = torch.zeros(self.window_len)

        return window, label


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader from a dataset.

    Args:
        dataset: PyTorch dataset.
        batch_size: Batch size.
        shuffle: Whether to shuffle.
        num_workers: Number of data loading workers.

    Returns:
        Configured DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test time series data loading")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV file")
    args = parser.parse_args()

    if args.data and Path(args.data).exists():
        df = load_csv_series(args.data)
        print(f"Loaded {len(df)} rows, {len(df.columns)} channels")
        ds = TimeSeriesDataset(df.values, window_len=608, horizon=96)
    else:
        data = np.sin(np.linspace(0, 50 * np.pi, 2000))
        ds = TimeSeriesDataset(data, window_len=608, horizon=96, stride=16)

    print(f"Dataset size: {len(ds)}")
    ctx, tgt = ds[0]
    print(f"Context shape: {ctx.shape}, Target shape: {tgt.shape}")

    loader = create_dataloader(ds, batch_size=8)
    batch_ctx, batch_tgt = next(iter(loader))
    print(f"Batch context: {batch_ctx.shape}, Batch target: {batch_tgt.shape}")
