# Time Series Foundation Model

Transformer-based time series model for forecasting and anomaly detection: patch-based tokenization, temporal attention, applied to financial fraud detection and infrastructure monitoring.

## What This Covers

- Patch-based time series tokenization (PatchTST-style)
- Temporal transformer with causal and bidirectional modes
- Multi-horizon forecasting with probabilistic outputs
- Anomaly detection: reconstruction error + attention-based scoring
- Financial fraud detection on transaction sequences
- Infrastructure monitoring: CPU/memory/latency anomalies
- Evaluation: MAE, MASE, CRPS, precision@k for anomalies

## Structure

```
├── src/
│   ├── model/
│   │   ├── patch_embed.py     # Patch-based tokenization
│   │   ├── transformer.py     # Temporal transformer
│   │   ├── forecaster.py      # Forecasting head
│   │   └── anomaly_head.py    # Anomaly scoring head
│   ├── data/
│   │   ├── loader.py          # Time series data loading
│   │   ├── preprocessing.py   # Normalization, windowing
│   │   └── synthetic.py       # Synthetic data generation
│   ├── tasks/
│   │   ├── forecasting.py     # Forecasting pipeline
│   │   ├── fraud_detection.py # Financial fraud detection
│   │   └── infra_monitor.py   # Infrastructure monitoring
│   ├── training/
│   │   └── trainer.py         # Training loop
│   └── evaluation/
│       └── metrics.py         # MAE, MASE, CRPS, precision@k
├── configs/
│   ├── forecast_config.yaml
│   └── anomaly_config.yaml
├── data/
│   └── sample/                # Sample time series data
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
# Run fraud detection
python -m src.tasks.fraud_detection --data data/sample/transactions.csv
# Run infra monitoring
python -m src.tasks.infra_monitor --data data/sample/metrics.csv
```
