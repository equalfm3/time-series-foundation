"""Temporal transformer with causal and bidirectional attention modes.

Processes patch embeddings through stacked self-attention layers with
configurable causal masking for autoregressive forecasting or full
bidirectional attention for anomaly detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    """Configuration for the temporal transformer.

    Attributes:
        d_model: Hidden dimension throughout the transformer.
        n_heads: Number of attention heads.
        n_layers: Number of transformer blocks.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        max_patches: Maximum number of patch tokens.
        causal: Whether to use causal (autoregressive) masking.
    """

    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    max_patches: int = 64
    causal: bool = True


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with optional causal masking.

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        dropout: Attention dropout probability.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head self-attention.

        Args:
            x: Input of shape (batch, seq_len, d_model).
            causal_mask: Optional boolean mask of shape (seq_len, seq_len).

        Returns:
            Tuple of (output, attention_weights).
        """
        B, S, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, S, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / self.scale  # (B, H, S, S)

        if causal_mask is not None:
            attn = attn.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = (attn_weights @ v).transpose(1, 2).reshape(B, S, D)
        return self.out_proj(out), attn_weights.mean(dim=1)  # avg over heads


class TransformerBlock(nn.Module):
    """Single transformer block: attention + feed-forward with residuals.

    Args:
        config: Transformer configuration.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(config.d_model, config.n_heads, config.dropout)
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with pre-norm residual connections.

        Args:
            x: Input of shape (batch, seq_len, d_model).
            causal_mask: Optional causal attention mask.

        Returns:
            Tuple of (output, attention_weights).
        """
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, causal_mask)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x, attn_weights


class TemporalTransformer(nn.Module):
    """Stack of transformer blocks for temporal sequence modeling.

    Supports both causal (autoregressive) and bidirectional modes.
    Returns hidden states and per-layer attention weights for downstream
    use in forecasting and anomaly detection.

    Args:
        config: Transformer configuration.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)

        # Pre-compute causal mask
        if config.causal:
            mask = torch.triu(
                torch.ones(config.max_patches, config.max_patches, dtype=torch.bool),
                diagonal=1,
            )
            self.register_buffer("causal_mask", mask)
        else:
            self.causal_mask: Optional[torch.Tensor] = None

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Process patch embeddings through the transformer stack.

        Args:
            x: Patch embeddings of shape (batch, num_patches, d_model).

        Returns:
            Tuple of (hidden_states, attention_weights_per_layer).
        """
        S = x.shape[1]
        mask = self.causal_mask[:S, :S] if self.causal_mask is not None else None

        all_attn_weights: list[torch.Tensor] = []
        for block in self.blocks:
            x, attn_w = block(x, mask)
            all_attn_weights.append(attn_w)

        return self.final_norm(x), all_attn_weights

    def count_parameters(self) -> dict[str, int]:
        """Count trainable parameters.

        Returns:
            Dictionary with total and per-component parameter counts.
        """
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "n_layers": self.config.n_layers}


if __name__ == "__main__":
    cfg = TransformerConfig(d_model=128, n_heads=8, n_layers=4, d_ff=512)
    model = TemporalTransformer(cfg)
    x = torch.randn(2, 32, 128)
    hidden, attn_list = model(x)
    print(f"Hidden shape: {hidden.shape}")
    print(f"Attention layers: {len(attn_list)}, each: {attn_list[0].shape}")
    print(f"Parameters: {model.count_parameters()}")
