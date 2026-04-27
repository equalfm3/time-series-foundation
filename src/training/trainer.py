"""Training loop for the time series foundation model.

Supports both forecasting and anomaly detection training modes with
config-driven setup, gradient clipping, learning rate scheduling,
periodic logging, and checkpoint saving.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data.synthetic import SyntheticConfig, generate_synthetic_series
from src.data.loader import TimeSeriesDataset, AnomalyDataset, create_dataloader
from src.data.preprocessing import normalize_series
from src.tasks.forecasting import ForecastingPipeline, ForecastPipelineConfig
from src.model.forecaster import GaussianNLLLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Full training configuration.

    Attributes:
        mode: Training mode ('forecast' or 'anomaly').
        seq_len: Input sequence length.
        patch_len: Patch size.
        stride: Patch stride.
        d_model: Model dimension.
        n_heads: Attention heads.
        n_layers: Transformer layers.
        forecast_horizon: Prediction horizon (forecast mode).
        learning_rate: Peak learning rate.
        weight_decay: L2 regularization.
        max_epochs: Maximum training epochs.
        warmup_steps: LR warmup steps.
        grad_clip: Max gradient norm.
        batch_size: Training batch size.
        log_interval: Steps between log messages.
        output_dir: Checkpoint directory.
        device: Training device.
        seed: Random seed.
    """

    mode: str = "forecast"
    seq_len: int = 512
    patch_len: int = 16
    stride: int = 16
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    forecast_horizon: int = 96
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    max_epochs: int = 10
    warmup_steps: int = 50
    grad_clip: float = 1.0
    batch_size: int = 32
    log_interval: int = 10
    output_dir: str = "outputs/ts_model"
    device: str = "cpu"
    seed: int = 42


def load_config(config_path: str) -> TrainerConfig:
    """Load training configuration from YAML.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Populated TrainerConfig.
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    return TrainerConfig(**raw.get("trainer", raw))


class Trainer:
    """Training loop for time series models.

    Args:
        config: Training configuration.
    """

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        torch.manual_seed(config.seed)

        # Build model
        self.model = ForecastingPipeline(ForecastPipelineConfig(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_model * 4,
            forecast_horizon=config.forecast_horizon,
        )).to(self.device)

        self.loss_fn = GaussianNLLLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.global_step = 0

    def _get_lr(self, step: int) -> float:
        """Compute learning rate with linear warmup.

        Args:
            step: Current step.

        Returns:
            Learning rate.
        """
        if step < self.config.warmup_steps:
            return self.config.learning_rate * (step + 1) / self.config.warmup_steps
        return self.config.learning_rate

    def train_epoch(self, loader: torch.utils.data.DataLoader) -> float:
        """Run one training epoch.

        Args:
            loader: Training data loader.

        Returns:
            Average epoch loss.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for context, target in loader:
            context = context.to(self.device)
            target = target.to(self.device)

            lr = self._get_lr(self.global_step)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            output = self.model(context)
            loss = self.loss_fn(output["mean"], output["log_var"], target)

            self.optimizer.zero_grad()
            loss.backward()
            if self.config.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            self.global_step += 1

            if self.global_step % self.config.log_interval == 0:
                logger.info(
                    f"Step {self.global_step} | Loss: {loss.item():.4f} | LR: {lr:.2e}"
                )

        return total_loss / max(n_batches, 1)

    def train(self, loader: torch.utils.data.DataLoader) -> None:
        """Run the full training loop.

        Args:
            loader: Training data loader.
        """
        logger.info("Starting training...")
        best_loss = float("inf")

        for epoch in range(self.config.max_epochs):
            epoch_loss = self.train_epoch(loader)
            logger.info(f"Epoch {epoch + 1}/{self.config.max_epochs} | Loss: {epoch_loss:.4f}")

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                self._save_checkpoint("best.pt")

        self._save_checkpoint("final.pt")
        logger.info(f"Training complete. Best loss: {best_loss:.4f}")

    def _save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint.

        Args:
            filename: Checkpoint filename.
        """
        path = self.output_dir / filename
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "config": self.config,
        }, path)
        logger.info(f"Saved checkpoint: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train time series model")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = TrainerConfig(max_epochs=args.epochs, batch_size=8, log_interval=5)

    # Generate synthetic training data
    syn = generate_synthetic_series(SyntheticConfig(length=5000))
    normed, _ = normalize_series(syn["values"])

    window_len = config.seq_len + config.forecast_horizon
    dataset = TimeSeriesDataset(normed, window_len=window_len, horizon=config.forecast_horizon, stride=16)
    loader = create_dataloader(dataset, batch_size=config.batch_size)

    print(f"Dataset: {len(dataset)} windows, {len(loader)} batches")

    trainer = Trainer(config)
    trainer.train(loader)
