# Time Series Foundation Model

Transformer-based foundation model for time series forecasting and anomaly detection, using patch-based tokenization, reversible instance normalization, and probabilistic output heads.

## Theory & Background

### Why Foundation Models for Time Series?

Traditional time series models (ARIMA, Prophet, exponential smoothing) are trained on a single dataset for a single task. When you encounter a new domain — say, switching from energy demand forecasting to financial fraud detection — you start from scratch. This is wasteful because many temporal patterns are universal: seasonality, trends, level shifts, and anomalous spikes appear across domains.

A foundation model for time series learns these universal patterns during pre-training on diverse datasets, then transfers to new domains with zero-shot or few-shot adaptation. The key insight is that **time series can be tokenized like text**. Instead of treating each time step as a token (which creates prohibitively long sequences), we group consecutive time steps into **patches** and project each patch into an embedding vector. This reduces sequence length by a factor of the patch size while preserving local temporal structure.

The result is a model that can forecast energy consumption, detect fraudulent transactions, and monitor server health — all with the same architecture, just different task heads.

### System Architecture

```mermaid
flowchart TD
    subgraph Input
        TS[Raw Time Series] --> RevIN[RevIN Normalization]
    end

    subgraph Tokenization
        RevIN --> Patch[Patch Extraction]
        Patch --> Proj[Linear Projection]
        Proj --> PE[+ Positional Encoding]
    end

    subgraph Transformer
        PE --> TB1[Transformer Block 1]
        TB1 --> TB2[Transformer Block 2]
        TB2 --> TBN[Transformer Block N]
        TBN --> FN[Final LayerNorm]
    end

    subgraph Task Heads
        FN --> FH[Forecasting Head]
        FN --> AH[Anomaly Head]
        FH --> Mean[Mean Prediction]
        FH --> Var[Variance Prediction]
        AH --> Recon[Reconstruction Score]
        AH --> Attn[Attention Entropy Score]
    end
```

### Patch-Based Tokenization

The core innovation from PatchTST is treating time series like images: just as ViT splits an image into patches, we split a time series into fixed-length segments. Given an input sequence of length $L$ with $C$ channels, we extract patches of length $P$ with stride $S$:

```math
N = \left\lfloor \frac{L - P}{S} \right\rfloor + 1
```

Each patch $\mathbf{p}_i \in \mathbb{R}^{P \times C}$ is flattened and linearly projected to a $D$-dimensional embedding:

```math
\mathbf{z}_i = \mathbf{W}_{\text{proj}} \cdot \text{flatten}(\mathbf{p}_i) + \mathbf{b}_{\text{proj}} + \mathbf{e}_i^{\text{pos}}
```

where $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{D \times (P \cdot C)}$ is the projection matrix and $\mathbf{e}_i^{\text{pos}}$ is a learnable positional encoding. This reduces the sequence length from $L$ to $N$ (typically $L/P$), making self-attention tractable. With $L = 512$ and $P = 16$, we get $N = 32$ tokens — a 16x reduction in sequence length and a 256x reduction in attention cost.

### Tokenization and Attention Flow

```mermaid
sequenceDiagram
    participant TS as Raw Time Series
    participant RV as RevIN
    participant PE as Patch Embedder
    participant TF as Transformer
    participant FH as Forecast Head
    participant AH as Anomaly Head

    TS->>RV: x ∈ ℝ^(L × C)
    RV->>RV: Compute μ, σ per instance
    RV->>PE: Normalized x
    PE->>PE: Unfold into N patches
    PE->>PE: Project to D dimensions
    PE->>PE: Add positional encoding
    PE->>TF: Patch embeddings (N × D)
    TF->>TF: Multi-head self-attention × L layers
    TF->>FH: Hidden states + pool → forecast
    TF->>AH: Hidden states + attention weights → anomaly scores
    FH-->>RV: Denormalize predictions
```

### Reversible Instance Normalization (RevIN)

Non-stationary time series (with shifting means and variances) are notoriously difficult for neural networks. RevIN solves this by normalizing each input instance independently and storing the statistics for denormalization at output time:

```math
\hat{x} = \gamma \cdot \frac{x - \mu}{\sigma + \epsilon} + \beta
```

where $\mu$ and $\sigma$ are the per-instance mean and standard deviation, and $\gamma$, $\beta$ are learnable affine parameters. At prediction time, the forecasting head's output is denormalized using the stored statistics, ensuring predictions are in the original scale. This is critical for non-stationary series where the distribution shifts between training and inference.

### Probabilistic Forecasting

The forecasting head produces both point predictions and uncertainty estimates. For each future time step $t + h$, the model outputs a mean $\hat{\mu}_h$ and log-variance $\log \hat{\sigma}_h^2$. The training loss is the Gaussian negative log-likelihood:

```math
\mathcal{L}_{\text{NLL}} = \frac{1}{2H} \sum_{h=1}^{H} \left[ \log \hat{\sigma}_h^2 + \frac{(y_{t+h} - \hat{\mu}_h)^2}{\hat{\sigma}_h^2} \right]
```

This loss jointly optimizes prediction accuracy (the squared error term) and calibration (the log-variance term). If the model is overconfident (small $\hat{\sigma}_h^2$), the squared error term dominates; if underconfident (large $\hat{\sigma}_h^2$), the log-variance penalty grows. The result is well-calibrated prediction intervals.

### Anomaly Detection

The anomaly head combines two complementary signals:

1. **Reconstruction error**: Each patch embedding is decoded back to the original patch values. Patches that the model cannot reconstruct well are likely anomalous.
2. **Attention entropy**: Anomalous patches tend to produce diffuse attention patterns (high entropy) because the model is uncertain about what to attend to.

The combined anomaly score for patch $i$ is:

```math
s_i = \alpha \cdot \|\mathbf{p}_i - \hat{\mathbf{p}}_i\|^2 + (1 - \alpha) \cdot H(\mathbf{a}_i)
```

where $\hat{\mathbf{p}}_i$ is the reconstructed patch, $H(\mathbf{a}_i)$ is the normalized entropy of the attention distribution for patch $i$, and $\alpha$ controls the balance (default 0.7 for reconstruction, 0.3 for attention). The threshold is set at the 95th percentile of scores on normal training data.

### Task Lifecycle

```mermaid
stateDiagram-v2
    [*] --> DataLoading: Start pipeline
    DataLoading --> Preprocessing: CSV loaded
    Preprocessing --> Normalization: Windows created
    Normalization --> PatchTokenization: RevIN applied
    PatchTokenization --> TransformerForward: Patches embedded
    TransformerForward --> Forecasting: Causal mode
    TransformerForward --> AnomalyDetection: Bidirectional mode
    Forecasting --> Denormalization: Mean + variance predicted
    AnomalyDetection --> Scoring: Recon + attention scores
    Denormalization --> Evaluation: Predictions in original scale
    Scoring --> Evaluation: Anomaly flags
    Evaluation --> [*]
```

### Training Pipeline

```mermaid
gantt
    title Foundation Model Training Pipeline
    dateFormat X
    axisFormat %s

    section Data Preparation
        Load CSV data          :0, 2
        Normalize (z-score)    :2, 3
        Create sliding windows :3, 5
        Build DataLoaders      :5, 6

    section Pre-training
        LR warmup              :6, 8
        Forecasting training   :8, 18
        Gradient clipping      :8, 18
        Checkpoint best model  :12, 13

    section Anomaly Calibration
        Run on normal data     :18, 20
        Fit threshold (95th)   :20, 21

    section Evaluation
        MAE / MASE / CRPS      :21, 23
        Precision@k / Recall@k :23, 25
```

### Tradeoffs and Alternatives

**Patch-based vs. point-based tokenization.** Point-based approaches (one token per time step) preserve maximum temporal resolution but create sequences of length $L$, making attention $O(L^2)$. Patch-based tokenization reduces this to $O(N^2)$ where $N = L/P$, a $P^2$-fold reduction. The tradeoff is that intra-patch dynamics are compressed into a single vector — fine for smooth signals, potentially lossy for high-frequency patterns. The stride parameter allows overlapping patches to mitigate this.

**Causal vs. bidirectional attention.** Forecasting uses causal masking (each patch can only attend to past patches), which is natural for autoregressive prediction. Anomaly detection uses bidirectional attention (each patch sees the full context), which is better for reconstruction-based scoring since anomalies are defined relative to their surrounding context. The `TemporalTransformer` supports both modes via a config flag.

**Gaussian NLL vs. quantile loss.** The probabilistic head assumes Gaussian outputs, which is a strong assumption. Quantile regression would be more flexible (no distributional assumption) but requires predicting multiple quantiles. The Gaussian approach is simpler and works well when the residuals are approximately normal, which RevIN helps ensure by normalizing the input distribution.

**RevIN vs. batch normalization.** Batch normalization computes statistics across the batch, which leaks information between samples and fails on non-stationary series. RevIN normalizes each instance independently and stores statistics for exact reversal, making it suitable for distribution-shifted inference. The learnable affine parameters ($\gamma$, $\beta$) add flexibility without compromising the per-instance property.

### Key References

- Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (PatchTST, 2023) — [arXiv](https://arxiv.org/abs/2211.14730)
- Kim et al., "Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift" (RevIN, 2022) — [arXiv](https://arxiv.org/abs/2105.02855)
- Das et al., "A Decoder-Only Foundation Model for Time-Series Forecasting" (TimesFM, 2024) — [arXiv](https://arxiv.org/abs/2310.10688)
- Xu et al., "Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy" (2022) — [arXiv](https://arxiv.org/abs/2110.02642)

## Real-World Applications

Time series foundation models enable organizations to deploy a single pre-trained model across multiple forecasting and monitoring tasks, dramatically reducing the cost of building domain-specific models from scratch.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Financial Services | Transaction fraud detection by modeling spending patterns as time series and flagging anomalous sequences using reconstruction error and attention-based scoring | Catches fraud patterns that rule-based systems miss, reducing false negatives while maintaining low false positive rates |
| Infrastructure & DevOps | Server health monitoring across CPU, memory, and latency metrics, with zero-shot anomaly detection on new service deployments | Eliminates the need to train separate anomaly detectors for each microservice, enabling instant monitoring of new deployments |
| Energy & Utilities | Multi-horizon demand forecasting with calibrated uncertainty intervals, enabling grid operators to plan reserves and balance supply | Improves reserve planning accuracy by providing probabilistic forecasts rather than point estimates, reducing both over-provisioning costs and blackout risk |
| Retail & Supply Chain | Demand forecasting across thousands of SKUs using a single foundation model, with few-shot adaptation to new product launches | Replaces hundreds of per-SKU models with one foundation model, cutting model maintenance costs while improving forecast accuracy on long-tail products |
| Manufacturing | Equipment degradation monitoring using sensor time series, detecting early signs of failure before they cause unplanned downtime | Reduces unplanned downtime by catching subtle degradation patterns weeks before failure, enabling proactive maintenance scheduling |

## Project Structure

```
time-series-foundation/
├── src/
│   ├── __init__.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── patch_embed.py         # Patch tokenization & RevIN
│   │   ├── transformer.py         # Temporal transformer (causal/bidirectional)
│   │   ├── forecaster.py          # Probabilistic forecasting head
│   │   └── anomaly_head.py        # Reconstruction + attention anomaly scoring
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py              # CSV loading & sliding-window datasets
│   │   ├── preprocessing.py       # Normalization, windowing, augmentation
│   │   └── synthetic.py           # Synthetic data generation
│   ├── tasks/
│   │   ├── __init__.py
│   │   ├── forecasting.py         # End-to-end forecasting pipeline
│   │   ├── fraud_detection.py     # Financial fraud detection
│   │   └── infra_monitor.py       # Infrastructure monitoring
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py             # Training loop with warmup & checkpointing
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py             # MAE, MASE, CRPS, Precision@k
├── configs/
│   ├── forecast_config.yaml
│   └── anomaly_config.yaml
├── data/
│   └── sample/
│       ├── transactions.csv
│       └── metrics.csv
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Train forecasting model
python -m src.training.trainer --config configs/forecast_config.yaml

# Run forecasting pipeline demo
python -m src.tasks.forecasting --horizon 96 --seq-len 512

# Run fraud detection
python -m src.tasks.fraud_detection --data data/sample/transactions.csv

# Run infrastructure monitoring
python -m src.tasks.infra_monitor --data data/sample/metrics.csv
```

## Implementation Details

### What makes this non-trivial

- **Patch extraction via `unfold`**: The `PatchEmbedding` module uses PyTorch's `Tensor.unfold()` to extract patches in a single vectorized operation, avoiding explicit loops. This handles both overlapping (`stride < patch_len`) and non-overlapping (`stride == patch_len`) configurations efficiently.

- **Dual attention modes in one transformer**: The `TemporalTransformer` supports both causal (autoregressive) and bidirectional attention via a single `causal` config flag. The causal mask is pre-computed as a buffer and sliced to the actual sequence length at runtime, avoiding repeated mask construction.

- **Gaussian NLL with joint calibration**: The `GaussianNLLLoss` optimizes both prediction accuracy and uncertainty calibration simultaneously. The log-variance parameterization ensures the variance is always positive without requiring explicit constraints, and the $\epsilon$ floor prevents numerical instability.

- **Dual-signal anomaly scoring**: The `AnomalyHead` combines reconstruction error (how well the model can reproduce the input) with attention entropy (how uncertain the model's attention patterns are). These signals are complementary — reconstruction catches magnitude anomalies while attention entropy catches structural anomalies.

- **Cyclic feature encoding for fraud detection**: Transaction features use sin/cos encoding for hour-of-day (`sin(2πh/24)`, `cos(2πh/24)`), preserving the cyclic nature of time. Log-scaling of amounts and inter-arrival times handles the heavy-tailed distributions typical of financial data.

- **CRPS evaluation for probabilistic forecasts**: The `crps_gaussian` metric uses the closed-form CRPS for Gaussian distributions, providing a proper scoring rule that evaluates both the location and spread of probabilistic predictions. This is more informative than MAE alone for assessing forecast quality.
