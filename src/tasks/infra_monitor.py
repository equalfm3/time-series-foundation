"""Infrastructure monitoring: CPU, memory, and latency anomaly detection.

Applies the patch transformer to multi-variate infrastructure metrics
to detect anomalous system behavior such as CPU spikes, memory leaks,
and latency degradation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.model.patch_embed import PatchEmbedding, PatchEmbedConfig
from src.model.transformer import TemporalTransformer, TransformerConfig
from src.model.anomaly_head import AnomalyHead, AnomalyConfig


@dataclass
class InfraConfig:
    """Configuration for infrastructure monitoring.

    Attributes:
        seq_len: Monitoring window length.
        patch_len: Patch size.
        stride: Patch stride.
        d_model: Model dimension.
        n_heads: Attention heads.
        n_layers: Transformer layers.
        num_metrics: Number of monitored metrics.
        alert_percentile: Percentile threshold for alerting.
    """

    seq_len: int = 512
    patch_len: int = 16
    stride: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    num_metrics: int = 3
    alert_percentile: float = 95.0


def prepare_infra_features(df: pd.DataFrame) -> np.ndarray:
    """Extract and normalize infrastructure metrics.

    Args:
        df: DataFrame with columns 'cpu_percent', 'memory_percent', 'latency_ms'.

    Returns:
        Normalized feature array of shape (length, 3).
    """
    cols = ["cpu_percent", "memory_percent", "latency_ms"]
    data = df[cols].values.astype(np.float32)

    # Per-channel z-score normalization
    mean = data.mean(axis=0, keepdims=True)
    std = data.std(axis=0, keepdims=True) + 1e-8
    return (data - mean) / std


class InfraMonitorPipeline(nn.Module):
    """Infrastructure anomaly detection pipeline.

    Monitors multi-variate system metrics and flags anomalous windows
    using reconstruction-based and attention-based scoring.

    Args:
        config: Infrastructure monitoring configuration.
    """

    def __init__(self, config: InfraConfig) -> None:
        super().__init__()
        self.config = config

        self.patch_embed = PatchEmbedding(PatchEmbedConfig(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
            num_channels=config.num_metrics,
            dropout=0.1,
        ))

        num_patches = self.patch_embed.num_patches
        self.transformer = TemporalTransformer(TransformerConfig(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_model * 4,
            max_patches=num_patches,
            causal=False,
        ))

        self.anomaly_head = AnomalyHead(AnomalyConfig(
            d_model=config.d_model,
            patch_len=config.patch_len,
            num_channels=config.num_metrics,
        ))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Score infrastructure metrics for anomalies.

        Args:
            x: Metrics tensor of shape (batch, seq_len, num_metrics).

        Returns:
            Dictionary with anomaly scores and flags.
        """
        patches = self.patch_embed.create_patches(x)
        embeddings = self.patch_embed(x)
        hidden, attn_weights = self.transformer(embeddings)
        return self.anomaly_head(hidden, patches, attn_weights)

    def monitor(
        self, features: np.ndarray, batch_size: int = 16
    ) -> dict[str, np.ndarray]:
        """Run anomaly detection on infrastructure metrics.

        Args:
            features: Normalized metrics of shape (length, num_metrics).
            batch_size: Processing batch size.

        Returns:
            Dictionary with per-timestep scores and alerts.
        """
        self.eval()
        seq_len = self.config.seq_len
        patch_len = self.config.patch_len

        score_map = np.zeros(len(features))
        count_map = np.zeros(len(features))

        n_windows = max(1, len(features) - seq_len + 1)

        with torch.no_grad():
            for start in range(0, n_windows, batch_size):
                batch_windows = []
                batch_starts = []
                for i in range(start, min(start + batch_size, n_windows)):
                    window = features[i : i + seq_len]
                    if len(window) == seq_len:
                        batch_windows.append(window)
                        batch_starts.append(i)

                if not batch_windows:
                    continue

                tensor = torch.tensor(np.stack(batch_windows), dtype=torch.float32)
                result = self.forward(tensor)
                scores = result["score"].numpy()

                for j, s in enumerate(batch_starts):
                    patch_scores = np.repeat(scores[j], patch_len)[:seq_len]
                    score_map[s : s + seq_len] += patch_scores
                    count_map[s : s + seq_len] += 1

        count_map = np.maximum(count_map, 1)
        avg_scores = score_map / count_map

        threshold = np.percentile(avg_scores, self.config.alert_percentile)
        alerts = (avg_scores > threshold).astype(int)

        return {
            "scores": avg_scores,
            "alerts": alerts,
            "threshold": threshold,
            "num_alerts": int(alerts.sum()),
        }


def generate_report(
    df: pd.DataFrame, results: dict[str, np.ndarray]
) -> str:
    """Generate a human-readable monitoring report.

    Args:
        df: Original metrics DataFrame.
        results: Output from InfraMonitorPipeline.monitor().

    Returns:
        Formatted report string.
    """
    n_total = len(df)
    n_alerts = results["num_alerts"]
    alert_rate = n_alerts / n_total * 100

    lines = [
        "=== Infrastructure Monitoring Report ===",
        f"Total time steps:  {n_total}",
        f"Alerts triggered:  {n_alerts} ({alert_rate:.1f}%)",
        f"Alert threshold:   {results['threshold']:.4f}",
        f"Score range:       [{results['scores'].min():.4f}, {results['scores'].max():.4f}]",
    ]

    # Top anomalous windows
    alert_idx = np.where(results["alerts"] == 1)[0]
    if len(alert_idx) > 0:
        lines.append(f"\nTop alert regions (first 5):")
        # Group consecutive alerts
        groups: list[tuple[int, int]] = []
        start = alert_idx[0]
        for i in range(1, len(alert_idx)):
            if alert_idx[i] != alert_idx[i - 1] + 1:
                groups.append((start, alert_idx[i - 1]))
                start = alert_idx[i]
        groups.append((start, alert_idx[-1]))

        for s, e in groups[:5]:
            lines.append(f"  Steps {s}-{e} (duration: {e - s + 1})")

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Infrastructure monitoring")
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    from src.data.synthetic import generate_infra_metrics

    if args.data and Path(args.data).exists():
        df = pd.read_csv(args.data)
    else:
        df = generate_infra_metrics(length=2000)

    features = prepare_infra_features(df)
    print(f"Metrics shape: {features.shape}")

    config = InfraConfig(seq_len=512, num_metrics=features.shape[1])
    model = InfraMonitorPipeline(config)

    results = model.monitor(features)
    report = generate_report(df, results)
    print(report)
