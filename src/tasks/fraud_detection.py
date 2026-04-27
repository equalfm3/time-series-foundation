"""Financial fraud detection on transaction sequences.

Treats transaction histories as time series and uses the patch transformer
to detect anomalous patterns. Features are extracted from transaction
amounts, inter-arrival times, and categorical encodings.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.model.patch_embed import PatchEmbedding, PatchEmbedConfig
from src.model.transformer import TemporalTransformer, TransformerConfig
from src.model.anomaly_head import AnomalyHead, AnomalyConfig


@dataclass
class FraudConfig:
    """Configuration for the fraud detection pipeline.

    Attributes:
        seq_len: Transaction sequence length.
        patch_len: Patch size.
        stride: Patch stride.
        d_model: Model dimension.
        n_heads: Attention heads.
        n_layers: Transformer layers.
        num_features: Number of transaction features.
        threshold_percentile: Percentile for anomaly threshold.
    """

    seq_len: int = 256
    patch_len: int = 8
    stride: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    num_features: int = 4
    threshold_percentile: float = 97.0


def prepare_transaction_features(df: pd.DataFrame) -> np.ndarray:
    """Extract numerical features from transaction data.

    Converts raw transaction records into a feature matrix suitable
    for the time series model. Features include log-amount, inter-arrival
    time, hour-of-day (sin/cos encoded), and category encoding.

    Args:
        df: Transaction DataFrame with columns 'amount', 'inter_time_hours',
            'hour_of_day', and 'category'.

    Returns:
        Feature array of shape (n_transactions, num_features).
    """
    features = []

    # Log-scaled amount
    features.append(np.log1p(df["amount"].values))

    # Inter-arrival time (log-scaled)
    features.append(np.log1p(df["inter_time_hours"].values))

    # Hour of day — cyclic encoding
    hour = df["hour_of_day"].values.astype(float)
    features.append(np.sin(2 * np.pi * hour / 24))
    features.append(np.cos(2 * np.pi * hour / 24))

    return np.stack(features, axis=-1).astype(np.float32)


class FraudDetectionPipeline(nn.Module):
    """Fraud detection using patch transformer anomaly scoring.

    Processes transaction sequences through the patch transformer and
    uses reconstruction error to identify fraudulent transactions.

    Args:
        config: Fraud detection configuration.
    """

    def __init__(self, config: FraudConfig) -> None:
        super().__init__()
        self.config = config

        self.patch_embed = PatchEmbedding(PatchEmbedConfig(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
            num_channels=config.num_features,
            dropout=0.1,
        ))

        num_patches = self.patch_embed.num_patches
        self.transformer = TemporalTransformer(TransformerConfig(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_model * 4,
            max_patches=num_patches,
            causal=False,  # Bidirectional for anomaly detection
        ))

        self.anomaly_head = AnomalyHead(AnomalyConfig(
            d_model=config.d_model,
            patch_len=config.patch_len,
            num_channels=config.num_features,
        ))

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Score transaction sequences for fraud.

        Args:
            x: Transaction features of shape (batch, seq_len, num_features).

        Returns:
            Dictionary with anomaly scores and predictions.
        """
        patches = self.patch_embed.create_patches(x)
        embeddings = self.patch_embed(x)
        hidden, attn_weights = self.transformer(embeddings)
        return self.anomaly_head(hidden, patches, attn_weights)

    def detect(
        self, features: np.ndarray, batch_size: int = 32
    ) -> dict[str, np.ndarray]:
        """Run fraud detection on a feature array.

        Args:
            features: Array of shape (n_transactions, num_features).
            batch_size: Processing batch size.

        Returns:
            Dictionary with 'scores' and 'is_fraud' arrays.
        """
        self.eval()
        seq_len = self.config.seq_len
        all_scores: list[np.ndarray] = []

        # Process in sliding windows
        n_windows = max(1, (len(features) - seq_len) + 1)
        score_map = np.zeros(len(features))
        count_map = np.zeros(len(features))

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
                scores = result["score"].numpy()  # (batch, num_patches)

                # Map patch scores back to original time steps
                for j, s in enumerate(batch_starts):
                    patch_scores = np.repeat(
                        scores[j], self.config.patch_len
                    )[: seq_len]
                    score_map[s : s + seq_len] += patch_scores
                    count_map[s : s + seq_len] += 1

        count_map = np.maximum(count_map, 1)
        avg_scores = score_map / count_map

        threshold = np.percentile(avg_scores, self.config.threshold_percentile)
        return {
            "scores": avg_scores,
            "is_fraud": (avg_scores > threshold).astype(int),
            "threshold": threshold,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud detection pipeline")
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    from src.data.synthetic import generate_fraud_transactions

    if args.data and Path(args.data).exists():
        df = pd.read_csv(args.data)
    else:
        df = generate_fraud_transactions(n_transactions=2000, fraud_ratio=0.03)

    features = prepare_transaction_features(df)
    print(f"Features shape: {features.shape}")

    config = FraudConfig(seq_len=256, num_features=features.shape[1])
    model = FraudDetectionPipeline(config)

    result = model.detect(features)
    print(f"Detected fraud: {result['is_fraud'].sum()} / {len(df)}")
    print(f"Threshold: {result['threshold']:.4f}")
    print(f"Score range: [{result['scores'].min():.4f}, {result['scores'].max():.4f}]")
