"""Synthetic data generation for time series experiments.

Generates realistic synthetic time series for forecasting benchmarks,
fraud detection scenarios, and infrastructure monitoring. Useful for
testing and demonstration without requiring real datasets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    """Configuration for synthetic time series generation.

    Attributes:
        length: Number of time steps.
        num_channels: Number of variates.
        trend_strength: Magnitude of linear trend component.
        seasonality_period: Period of the seasonal component.
        noise_std: Standard deviation of Gaussian noise.
        anomaly_ratio: Fraction of time steps that are anomalous.
        seed: Random seed for reproducibility.
    """

    length: int = 2000
    num_channels: int = 1
    trend_strength: float = 0.001
    seasonality_period: float = 100.0
    noise_std: float = 0.1
    anomaly_ratio: float = 0.02
    seed: int = 42


def generate_synthetic_series(config: SyntheticConfig) -> dict[str, np.ndarray]:
    """Generate a synthetic time series with trend, seasonality, and anomalies.

    The series is composed of:
    - Linear trend
    - Sinusoidal seasonality
    - Gaussian noise
    - Point anomalies (random spikes)

    Args:
        config: Generation configuration.

    Returns:
        Dictionary with 'values' (length, channels), 'labels' (length,),
        and 'timestamps' arrays.
    """
    rng = np.random.default_rng(config.seed)
    t = np.arange(config.length, dtype=np.float64)

    # Base components
    trend = config.trend_strength * t
    seasonal = np.sin(2 * np.pi * t / config.seasonality_period)
    noise = rng.normal(0, config.noise_std, config.length)

    values = trend + seasonal + noise

    # Inject anomalies
    labels = np.zeros(config.length, dtype=np.int32)
    n_anomalies = int(config.length * config.anomaly_ratio)
    anomaly_idx = rng.choice(config.length, size=n_anomalies, replace=False)
    anomaly_magnitudes = rng.uniform(3, 6, size=n_anomalies) * rng.choice(
        [-1, 1], size=n_anomalies
    )
    values[anomaly_idx] += anomaly_magnitudes
    labels[anomaly_idx] = 1

    # Multi-channel: replicate with phase shifts
    if config.num_channels > 1:
        channels = [values]
        for c in range(1, config.num_channels):
            phase = 2 * np.pi * c / config.num_channels
            ch = trend + np.sin(2 * np.pi * t / config.seasonality_period + phase)
            ch += rng.normal(0, config.noise_std, config.length)
            channels.append(ch)
        values = np.stack(channels, axis=-1)
    else:
        values = values[:, np.newaxis]

    timestamps = pd.date_range("2023-01-01", periods=config.length, freq="h")

    return {
        "values": values,
        "labels": labels,
        "timestamps": timestamps.values,
    }


def generate_fraud_transactions(
    n_transactions: int = 5000,
    fraud_ratio: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic financial transaction data for fraud detection.

    Creates a sequence of transactions with features like amount, time
    between transactions, merchant category, and a binary fraud label.

    Args:
        n_transactions: Total number of transactions.
        fraud_ratio: Fraction of fraudulent transactions.
        seed: Random seed.

    Returns:
        DataFrame with transaction features and 'is_fraud' label.
    """
    rng = np.random.default_rng(seed)

    # Normal transaction amounts follow log-normal distribution
    amounts = rng.lognormal(mean=3.5, sigma=1.0, size=n_transactions)
    amounts = np.clip(amounts, 1.0, 10000.0)

    # Time between transactions (hours)
    inter_times = rng.exponential(scale=2.0, size=n_transactions)

    # Merchant categories
    categories = rng.choice(
        ["grocery", "restaurant", "online", "gas", "travel", "atm"],
        size=n_transactions,
        p=[0.25, 0.20, 0.25, 0.15, 0.10, 0.05],
    )

    # Hour of day (cyclic feature)
    hours = rng.choice(24, size=n_transactions)

    # Fraud labels
    is_fraud = np.zeros(n_transactions, dtype=np.int32)
    n_fraud = int(n_transactions * fraud_ratio)
    fraud_idx = rng.choice(n_transactions, size=n_fraud, replace=False)
    is_fraud[fraud_idx] = 1

    # Modify fraud transactions to have unusual patterns
    amounts[fraud_idx] *= rng.uniform(3, 10, size=n_fraud)
    inter_times[fraud_idx] *= rng.uniform(0.01, 0.2, size=n_fraud)

    timestamps = pd.date_range("2023-01-01", periods=n_transactions, freq="h")

    return pd.DataFrame({
        "timestamp": timestamps,
        "amount": amounts.round(2),
        "inter_time_hours": inter_times.round(4),
        "category": categories,
        "hour_of_day": hours,
        "is_fraud": is_fraud,
    })


def generate_infra_metrics(
    length: int = 3000, seed: int = 42
) -> pd.DataFrame:
    """Generate synthetic infrastructure monitoring metrics.

    Simulates CPU usage, memory usage, and request latency with
    occasional anomalous spikes representing incidents.

    Args:
        length: Number of time steps.
        seed: Random seed.

    Returns:
        DataFrame with metric columns and 'is_anomaly' label.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)

    # CPU: daily pattern + noise
    cpu = 30 + 20 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 3, length)
    cpu = np.clip(cpu, 0, 100)

    # Memory: slow upward trend + noise
    memory = 40 + 0.005 * t + rng.normal(0, 2, length)
    memory = np.clip(memory, 0, 100)

    # Latency: base + spikes
    latency = 50 + 10 * np.sin(2 * np.pi * t / 288) + rng.exponential(5, length)

    # Inject anomalies
    labels = np.zeros(length, dtype=np.int32)
    n_anomalies = int(length * 0.02)
    anomaly_idx = rng.choice(length, size=n_anomalies, replace=False)
    labels[anomaly_idx] = 1

    cpu[anomaly_idx] += rng.uniform(30, 60, size=n_anomalies)
    cpu = np.clip(cpu, 0, 100)
    latency[anomaly_idx] *= rng.uniform(3, 8, size=n_anomalies)

    timestamps = pd.date_range("2023-01-01", periods=length, freq="5min")

    return pd.DataFrame({
        "timestamp": timestamps,
        "cpu_percent": cpu.round(2),
        "memory_percent": memory.round(2),
        "latency_ms": latency.round(2),
        "is_anomaly": labels,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic time series data")
    parser.add_argument("--output-dir", type=str, default="data/sample")
    parser.add_argument("--length", type=int, default=2000)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = SyntheticConfig(length=args.length)
    series = generate_synthetic_series(cfg)
    print(f"Synthetic series: {series['values'].shape}, anomalies: {series['labels'].sum()}")

    fraud_df = generate_fraud_transactions()
    fraud_df.to_csv(out / "transactions.csv", index=False)
    print(f"Fraud transactions: {len(fraud_df)}, fraud rate: {fraud_df['is_fraud'].mean():.3f}")

    infra_df = generate_infra_metrics()
    infra_df.to_csv(out / "metrics.csv", index=False)
    print(f"Infra metrics: {len(infra_df)}, anomaly rate: {infra_df['is_anomaly'].mean():.3f}")
