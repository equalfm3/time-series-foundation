"""Multi-horizon forecasting pipeline.

End-to-end pipeline that combines patch embedding, temporal transformer,
and forecasting head to produce probabilistic multi-step predictions
from raw time series input.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.model.patch_embed import PatchEmbedding, PatchEmbedConfig, RevIN
from src.model.transformer import TemporalTransformer, TransformerConfig
from src.model.forecaster import ForecastingHead, ForecastConfig, GaussianNLLLoss


@dataclass
class ForecastPipelineConfig:
    """Full configuration for the forecasting pipeline.

    Attributes:
        seq_len: Input context length.
        patch_len: Patch size for tokenization.
        stride: Stride between patches.
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer layers.
        d_ff: Feed-forward hidden dimension.
        forecast_horizon: Number of steps to predict.
        num_channels: Number of input variates.
        probabilistic: Whether to produce uncertainty estimates.
        dropout: Dropout probability.
    """

    seq_len: int = 512
    patch_len: int = 16
    stride: int = 16
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 512
    forecast_horizon: int = 96
    num_channels: int = 1
    probabilistic: bool = True
    dropout: float = 0.1


class ForecastingPipeline(nn.Module):
    """End-to-end forecasting model.

    Chains RevIN normalization, patch embedding, temporal transformer,
    and forecasting head into a single forward pass.

    Args:
        config: Pipeline configuration.
    """

    def __init__(self, config: ForecastPipelineConfig) -> None:
        super().__init__()
        self.config = config

        self.revin = RevIN(config.num_channels)

        self.patch_embed = PatchEmbedding(PatchEmbedConfig(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
            num_channels=config.num_channels,
            dropout=config.dropout,
        ))

        num_patches = self.patch_embed.num_patches
        self.transformer = TemporalTransformer(TransformerConfig(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
            max_patches=num_patches,
            causal=True,
        ))

        self.forecast_head = ForecastingHead(ForecastConfig(
            d_model=config.d_model,
            forecast_horizon=config.forecast_horizon,
            num_channels=config.num_channels,
            probabilistic=config.probabilistic,
        ))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Generate forecasts from raw time series.

        Args:
            x: Input of shape (batch, seq_len, num_channels).

        Returns:
            Dictionary with 'mean' and optionally 'log_var' predictions.
        """
        x = self.revin(x, mode="norm")
        embeddings = self.patch_embed(x)
        hidden, _ = self.transformer(embeddings)
        output = self.forecast_head(hidden)

        # Denormalize predictions
        output["mean"] = self.revin(output["mean"], mode="denorm")
        return output

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Numpy-friendly prediction interface.

        Args:
            x: Input array of shape (seq_len,) or (seq_len, channels).

        Returns:
            Dictionary with numpy arrays for 'mean' and optionally 'std'.
        """
        if x.ndim == 1:
            x = x[:, np.newaxis]
        tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)

        self.eval()
        with torch.no_grad():
            output = self.forward(tensor)

        result: dict[str, np.ndarray] = {
            "mean": output["mean"].squeeze(0).numpy(),
        }
        if "log_var" in output:
            result["std"] = torch.exp(0.5 * output["log_var"]).squeeze(0).numpy()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forecasting pipeline demo")
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    config = ForecastPipelineConfig(
        seq_len=args.seq_len, forecast_horizon=args.horizon
    )
    model = ForecastingPipeline(config)

    # Synthetic input
    t = np.linspace(0, 20 * np.pi, args.seq_len)
    x = np.sin(t) + np.random.randn(args.seq_len) * 0.1

    result = model.predict(x)
    print(f"Input length:    {args.seq_len}")
    print(f"Forecast shape:  {result['mean'].shape}")
    if "std" in result:
        print(f"Uncertainty avg: {result['std'].mean():.4f}")

    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
