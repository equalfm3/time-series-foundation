"""Anomaly scoring head using reconstruction error and attention-based scoring.

Combines two complementary signals: how well the model can reconstruct
the input (reconstruction error) and how unusual the attention patterns
are (attention entropy). High scores indicate anomalous time steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AnomalyConfig:
    """Configuration for the anomaly detection head.

    Attributes:
        d_model: Input dimension from the transformer.
        patch_len: Original patch length for reconstruction target.
        num_channels: Number of input variates.
        hidden_dim: Hidden dimension in the reconstruction decoder.
        recon_weight: Weight for reconstruction error in final score.
        attn_weight: Weight for attention-based score.
    """

    d_model: int = 128
    patch_len: int = 16
    num_channels: int = 1
    hidden_dim: int = 256
    recon_weight: float = 0.7
    attn_weight: float = 0.3


class AnomalyHead(nn.Module):
    """Anomaly detection via reconstruction error and attention analysis.

    The reconstruction decoder maps each patch embedding back to the
    original patch values. Patches with high reconstruction error are
    likely anomalous. Attention entropy provides a complementary signal:
    anomalous patches tend to have diffuse attention patterns.

    Args:
        config: Anomaly detection configuration.
    """

    def __init__(self, config: AnomalyConfig) -> None:
        super().__init__()
        self.config = config
        output_dim = config.patch_len * config.num_channels

        self.decoder = nn.Sequential(
            nn.Linear(config.d_model, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.hidden_dim, output_dim),
        )

        # Learnable threshold (initialized at 95th percentile heuristic)
        self.threshold = nn.Parameter(torch.tensor(2.0), requires_grad=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize decoder weights."""
        for module in self.decoder:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def reconstruct(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Reconstruct original patch values from hidden states.

        Args:
            hidden_states: Shape (batch, num_patches, d_model).

        Returns:
            Reconstructed patches of shape (batch, num_patches, patch_len * channels).
        """
        return self.decoder(hidden_states)

    def reconstruction_score(
        self, hidden_states: torch.Tensor, original_patches: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-patch reconstruction error.

        Args:
            hidden_states: Shape (batch, num_patches, d_model).
            original_patches: Shape (batch, num_patches, patch_len * channels).

        Returns:
            Reconstruction error per patch of shape (batch, num_patches).
        """
        reconstructed = self.reconstruct(hidden_states)
        error = F.mse_loss(reconstructed, original_patches, reduction="none")
        return error.mean(dim=-1)  # (B, N)

    @staticmethod
    def attention_score(attn_weights: list[torch.Tensor]) -> torch.Tensor:
        """Compute anomaly score from attention entropy.

        High entropy means the model is uncertain about which patches
        to attend to, which correlates with anomalous inputs.

        Args:
            attn_weights: List of attention weight tensors, each
                of shape (batch, num_patches, num_patches).

        Returns:
            Attention-based anomaly score per patch of shape (batch, num_patches).
        """
        # Average attention across layers
        stacked = torch.stack(attn_weights, dim=0)  # (L, B, N, N)
        avg_attn = stacked.mean(dim=0)  # (B, N, N)

        # Compute entropy of attention distribution for each query patch
        entropy = -(avg_attn * (avg_attn + 1e-10).log()).sum(dim=-1)  # (B, N)

        # Normalize to [0, 1] range per sample
        min_e = entropy.min(dim=-1, keepdim=True).values
        max_e = entropy.max(dim=-1, keepdim=True).values
        return (entropy - min_e) / (max_e - min_e + 1e-10)

    def forward(
        self,
        hidden_states: torch.Tensor,
        original_patches: torch.Tensor,
        attn_weights: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute combined anomaly scores.

        Args:
            hidden_states: Shape (batch, num_patches, d_model).
            original_patches: Shape (batch, num_patches, patch_len * channels).
            attn_weights: Per-layer attention weights.

        Returns:
            Dictionary with 'score', 'recon_score', 'attn_score', and 'is_anomaly'.
        """
        recon = self.reconstruction_score(hidden_states, original_patches)
        attn = self.attention_score(attn_weights)

        combined = (
            self.config.recon_weight * recon + self.config.attn_weight * attn
        )

        return {
            "score": combined,
            "recon_score": recon,
            "attn_score": attn,
            "is_anomaly": combined > self.threshold,
        }

    def fit_threshold(self, scores: torch.Tensor, percentile: float = 95.0) -> None:
        """Set threshold from training data scores.

        Args:
            scores: Anomaly scores from normal training data.
            percentile: Percentile to use as threshold.
        """
        k = int(len(scores) * percentile / 100.0)
        sorted_scores, _ = scores.flatten().sort()
        self.threshold.data = sorted_scores[min(k, len(sorted_scores) - 1)].clone()


if __name__ == "__main__":
    cfg = AnomalyConfig(d_model=128, patch_len=16, num_channels=1)
    head = AnomalyHead(cfg)

    B, N, D = 4, 32, 128
    hidden = torch.randn(B, N, D)
    patches = torch.randn(B, N, 16)
    attn = [torch.softmax(torch.randn(B, N, N), dim=-1) for _ in range(4)]

    result = head(hidden, patches, attn)
    print(f"Score shape:     {result['score'].shape}")
    print(f"Is anomaly:      {result['is_anomaly'].sum().item()} / {B * N}")
    print(f"Recon score avg: {result['recon_score'].mean().item():.4f}")
    print(f"Attn score avg:  {result['attn_score'].mean().item():.4f}")
