"""Multi-horizon forecasting head with probabilistic outputs.

Takes transformer hidden states and produces point forecasts plus
uncertainty estimates (mean and variance) for each future time step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ForecastConfig:
    """Configuration for the forecasting head.

    Attributes:
        d_model: Input dimension from the transformer.
        forecast_horizon: Number of future time steps to predict.
        num_channels: Number of output variates.
        hidden_dim: Hidden dimension in the projection MLP.
        probabilistic: Whether to output mean + variance (True) or point only.
    """

    d_model: int = 128
    forecast_horizon: int = 96
    num_channels: int = 1
    hidden_dim: int = 256
    probabilistic: bool = True


class ForecastingHead(nn.Module):
    """Project transformer hidden states to multi-step forecasts.

    Uses a two-layer MLP that maps the final hidden representation to
    forecast_horizon * num_channels outputs. In probabilistic mode,
    produces both mean and log-variance for each prediction.

    Args:
        config: Forecasting head configuration.
    """

    def __init__(self, config: ForecastConfig) -> None:
        super().__init__()
        self.horizon = config.forecast_horizon
        self.num_channels = config.num_channels
        self.probabilistic = config.probabilistic

        output_dim = config.forecast_horizon * config.num_channels
        if config.probabilistic:
            output_dim *= 2  # mean + log_variance

        self.flatten_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(config.d_model, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.hidden_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize head weights."""
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Generate multi-horizon forecasts from transformer output.

        Args:
            hidden_states: Transformer output of shape (batch, num_patches, d_model).

        Returns:
            Dictionary with 'mean' of shape (batch, horizon, channels) and
            optionally 'log_var' of the same shape.
        """
        # Pool across patch dimension
        pooled = self.flatten_pool(
            hidden_states.transpose(1, 2)
        ).squeeze(-1)  # (B, d_model)

        raw = self.head(pooled)  # (B, output_dim)

        if self.probabilistic:
            half = raw.shape[-1] // 2
            mean = raw[:, :half].reshape(-1, self.horizon, self.num_channels)
            log_var = raw[:, half:].reshape(-1, self.horizon, self.num_channels)
            return {"mean": mean, "log_var": log_var}
        else:
            mean = raw.reshape(-1, self.horizon, self.num_channels)
            return {"mean": mean}


class GaussianNLLLoss(nn.Module):
    """Negative log-likelihood loss for Gaussian probabilistic forecasts.

    Penalizes both prediction error and uncertainty calibration.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self, mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute Gaussian NLL loss.

        Args:
            mean: Predicted mean of shape (batch, horizon, channels).
            log_var: Predicted log-variance of same shape.
            target: Ground truth of same shape.

        Returns:
            Scalar loss value.
        """
        var = torch.exp(log_var) + self.eps
        nll = 0.5 * (log_var + (target - mean) ** 2 / var)
        return nll.mean()


if __name__ == "__main__":
    cfg = ForecastConfig(d_model=128, forecast_horizon=96, probabilistic=True)
    head = ForecastingHead(cfg)
    hidden = torch.randn(4, 32, 128)
    output = head(hidden)
    print(f"Mean shape:    {output['mean'].shape}")
    print(f"Log-var shape: {output['log_var'].shape}")

    loss_fn = GaussianNLLLoss()
    target = torch.randn(4, 96, 1)
    loss = loss_fn(output["mean"], output["log_var"], target)
    print(f"NLL loss: {loss.item():.4f}")
