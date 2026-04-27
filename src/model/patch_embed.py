"""Patch-based tokenization for time series (PatchTST-style).

Segments a univariate or multivariate time series into fixed-length patches,
projects each patch into a d-dimensional embedding, and adds learnable
positional encodings so the transformer can reason about temporal order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PatchEmbedConfig:
    """Configuration for patch embedding.

    Attributes:
        seq_len: Length of the input time series window.
        patch_len: Number of time steps per patch.
        stride: Stride between consecutive patches.
        d_model: Embedding dimension for each patch token.
        num_channels: Number of input variates (1 for univariate).
        dropout: Dropout applied after embedding.
    """

    seq_len: int = 512
    patch_len: int = 16
    stride: int = 16
    d_model: int = 128
    num_channels: int = 1
    dropout: float = 0.1


class PatchEmbedding(nn.Module):
    """Convert raw time series into a sequence of patch embeddings.

    Each patch of length P is linearly projected to d_model dimensions.
    A learnable positional encoding is added to preserve temporal order.

    Args:
        config: Patch embedding configuration.
    """

    def __init__(self, config: PatchEmbedConfig) -> None:
        super().__init__()
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.d_model = config.d_model
        self.num_channels = config.num_channels

        # Number of patches produced from the input
        self.num_patches = (config.seq_len - config.patch_len) // config.stride + 1

        # Linear projection from raw patch values to d_model
        self.projection = nn.Linear(config.patch_len * config.num_channels, config.d_model)

        # Learnable positional encoding
        self.position_embed = nn.Parameter(
            torch.randn(1, self.num_patches, config.d_model) * 0.02
        )

        self.layer_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize projection weights with Xavier uniform."""
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def create_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Segment time series into overlapping or non-overlapping patches.

        Args:
            x: Input tensor of shape (batch, seq_len, num_channels).

        Returns:
            Patches of shape (batch, num_patches, patch_len * num_channels).
        """
        batch_size = x.shape[0]
        # Unfold along the time dimension
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # patches: (batch, num_patches, num_channels, patch_len)
        patches = patches.reshape(batch_size, self.num_patches, -1)
        return patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed time series patches.

        Args:
            x: Input tensor of shape (batch, seq_len, num_channels).

        Returns:
            Patch embeddings of shape (batch, num_patches, d_model).
        """
        patches = self.create_patches(x)  # (B, N, P*C)
        embeddings = self.projection(patches)  # (B, N, D)
        embeddings = embeddings + self.position_embed[:, : embeddings.shape[1], :]
        embeddings = self.layer_norm(embeddings)
        return self.dropout(embeddings)


class RevIN(nn.Module):
    """Reversible Instance Normalization for time series.

    Normalizes each sample independently and stores statistics for
    denormalization during inference. Stabilizes training on non-stationary
    time series.

    Args:
        num_channels: Number of input variates.
        eps: Small constant for numerical stability.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(1, 1, num_channels))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_channels))
        self._mean: torch.Tensor | None = None
        self._std: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """Apply or reverse instance normalization.

        Args:
            x: Input tensor of shape (batch, seq_len, num_channels).
            mode: 'norm' to normalize, 'denorm' to reverse.

        Returns:
            Normalized or denormalized tensor.
        """
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._std = (x.std(dim=1, keepdim=True) + self.eps).detach()
            x = (x - self._mean) / self._std
            return x * self.affine_weight + self.affine_bias
        else:
            assert self._mean is not None and self._std is not None
            x = (x - self.affine_bias) / self.affine_weight
            return x * self._std + self._mean


if __name__ == "__main__":
    config = PatchEmbedConfig(seq_len=512, patch_len=16, stride=16, d_model=128)
    embedder = PatchEmbedding(config)
    x = torch.randn(4, 512, 1)
    out = embedder(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Num patches:  {embedder.num_patches}")

    revin = RevIN(num_channels=1)
    normed = revin(x, mode="norm")
    restored = revin(normed, mode="denorm")
    print(f"RevIN error:  {(x - restored).abs().max().item():.6f}")
