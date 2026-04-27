"""Time series preprocessing: normalization, windowing, and augmentation.

Provides standard preprocessing steps for time series data including
instance normalization, sliding window creation, and data augmentation
techniques for improving model robustness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class NormStats:
    """Normalization statistics for reversible transforms.

    Attributes:
        mean: Per-channel mean values.
        std: Per-channel standard deviations.
        method: Normalization method used ('zscore' or 'minmax').
        min_val: Per-channel minimum (for minmax).
        max_val: Per-channel maximum (for minmax).
    """

    mean: np.ndarray
    std: np.ndarray
    method: str = "zscore"
    min_val: Optional[np.ndarray] = None
    max_val: Optional[np.ndarray] = None


def normalize_series(
    data: np.ndarray, method: str = "zscore", eps: float = 1e-8
) -> tuple[np.ndarray, NormStats]:
    """Normalize a time series array.

    Args:
        data: Array of shape (length, channels) or (length,).
        method: 'zscore' for zero-mean unit-variance, 'minmax' for [0, 1] scaling.
        eps: Small constant for numerical stability.

    Returns:
        Tuple of (normalized_data, stats) where stats can reverse the transform.
    """
    if data.ndim == 1:
        data = data[:, np.newaxis]

    if method == "zscore":
        mean = data.mean(axis=0)
        std = data.std(axis=0) + eps
        normed = (data - mean) / std
        return normed, NormStats(mean=mean, std=std, method="zscore")
    elif method == "minmax":
        min_val = data.min(axis=0)
        max_val = data.max(axis=0)
        range_val = max_val - min_val + eps
        normed = (data - min_val) / range_val
        mean = data.mean(axis=0)
        std = data.std(axis=0) + eps
        return normed, NormStats(
            mean=mean, std=std, method="minmax", min_val=min_val, max_val=max_val
        )
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def denormalize_series(data: np.ndarray, stats: NormStats) -> np.ndarray:
    """Reverse normalization using stored statistics.

    Args:
        data: Normalized array of shape (length, channels).
        stats: Statistics from the normalize_series call.

    Returns:
        Denormalized array.
    """
    if stats.method == "zscore":
        return data * stats.std + stats.mean
    elif stats.method == "minmax":
        assert stats.min_val is not None and stats.max_val is not None
        range_val = stats.max_val - stats.min_val + 1e-8
        return data * range_val + stats.min_val
    else:
        raise ValueError(f"Unknown method: {stats.method}")


def create_windows(
    data: np.ndarray,
    window_len: int,
    stride: int = 1,
    labels: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Create sliding windows from a time series.

    Args:
        data: Array of shape (length, channels).
        window_len: Length of each window.
        stride: Step between consecutive windows.
        labels: Optional per-timestep labels of shape (length,).

    Returns:
        Tuple of (windows, window_labels) where windows has shape
        (num_windows, window_len, channels).
    """
    if data.ndim == 1:
        data = data[:, np.newaxis]

    num_windows = (len(data) - window_len) // stride + 1
    windows = np.stack([
        data[i * stride : i * stride + window_len]
        for i in range(num_windows)
    ])

    window_labels = None
    if labels is not None:
        window_labels = np.stack([
            labels[i * stride : i * stride + window_len]
            for i in range(num_windows)
        ])

    return windows, window_labels


def add_noise(data: np.ndarray, noise_std: float = 0.01) -> np.ndarray:
    """Add Gaussian noise for data augmentation.

    Args:
        data: Input array.
        noise_std: Standard deviation of the noise.

    Returns:
        Noisy copy of the data.
    """
    return data + np.random.randn(*data.shape) * noise_std


def time_warp(data: np.ndarray, sigma: float = 0.2) -> np.ndarray:
    """Apply smooth time warping augmentation.

    Generates a smooth random warping path and resamples the time series
    along it. Useful for making models robust to temporal distortions.

    Args:
        data: Array of shape (length, channels).
        sigma: Controls the magnitude of warping.

    Returns:
        Time-warped array of the same shape.
    """
    length = len(data)
    # Generate smooth warping path via cumulative random walk
    warp = np.cumsum(np.random.randn(length) * sigma)
    warp = warp - warp.min()
    warp = warp / (warp.max() + 1e-8) * (length - 1)
    warp = np.clip(warp, 0, length - 1)

    # Linear interpolation along warped indices
    indices = warp.astype(int)
    fractions = warp - indices
    indices_next = np.minimum(indices + 1, length - 1)

    if data.ndim == 1:
        return data[indices] * (1 - fractions) + data[indices_next] * fractions
    else:
        fractions = fractions[:, np.newaxis]
        return data[indices] * (1 - fractions) + data[indices_next] * fractions


if __name__ == "__main__":
    # Demo preprocessing pipeline
    rng = np.random.default_rng(42)
    raw = np.sin(np.linspace(0, 20 * np.pi, 1000)) + rng.normal(0, 0.1, 1000)

    normed, stats = normalize_series(raw, method="zscore")
    restored = denormalize_series(normed, stats)
    print(f"Normalization roundtrip error: {np.abs(raw[:, None] - restored).max():.8f}")

    windows, _ = create_windows(normed, window_len=128, stride=32)
    print(f"Windows shape: {windows.shape}")

    noisy = add_noise(normed, noise_std=0.05)
    warped = time_warp(normed, sigma=0.2)
    print(f"Augmented shapes: noise={noisy.shape}, warp={warped.shape}")
