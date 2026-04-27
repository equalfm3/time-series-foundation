"""Evaluation metrics for forecasting and anomaly detection.

Implements standard time series evaluation metrics:
- MAE: Mean Absolute Error for point forecasts
- MASE: Mean Absolute Scaled Error (scale-free comparison)
- CRPS: Continuous Ranked Probability Score for probabilistic forecasts
- Precision@k: Top-k precision for anomaly detection ranking
"""

from __future__ import annotations

import math

import numpy as np


def mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Absolute Error.

    Args:
        predictions: Predicted values of shape (...).
        targets: Ground truth values of same shape.

    Returns:
        Scalar MAE value.
    """
    return float(np.mean(np.abs(predictions - targets)))


def mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Squared Error.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Scalar MSE value.
    """
    return float(np.mean((predictions - targets) ** 2))


def rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Root Mean Squared Error.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Scalar RMSE value.
    """
    return math.sqrt(mse(predictions, targets))


def mase(
    predictions: np.ndarray,
    targets: np.ndarray,
    training_series: np.ndarray,
    seasonality: int = 1,
) -> float:
    """Compute Mean Absolute Scaled Error.

    MASE normalizes the MAE by the in-sample naive forecast error,
    making it scale-independent and suitable for comparing across
    different time series.

    Args:
        predictions: Predicted values of shape (horizon,) or (horizon, channels).
        targets: Ground truth of same shape.
        training_series: Historical training data for computing the scaling factor.
        seasonality: Seasonal period for the naive forecast (1 = random walk).

    Returns:
        Scalar MASE value. Values < 1 beat the naive forecast.
    """
    # In-sample naive forecast error
    naive_errors = np.abs(
        training_series[seasonality:] - training_series[:-seasonality]
    )
    scale = np.mean(naive_errors)

    if scale < 1e-10:
        return float("inf")

    return float(np.mean(np.abs(predictions - targets)) / scale)


def crps_gaussian(
    mean: np.ndarray, std: np.ndarray, target: np.ndarray
) -> float:
    """Compute Continuous Ranked Probability Score for Gaussian predictions.

    CRPS measures the quality of probabilistic forecasts. For a Gaussian
    predictive distribution, it has a closed-form solution.

    Args:
        mean: Predicted mean of shape (...).
        std: Predicted standard deviation of same shape.
        target: Observed values of same shape.

    Returns:
        Average CRPS value (lower is better).
    """
    std = np.maximum(std, 1e-8)
    z = (target - mean) / std

    # Standard normal PDF and CDF
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + _erf_approx(z / math.sqrt(2)))

    crps = std * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _erf_approx(x: np.ndarray) -> np.ndarray:
    """Approximate error function using Abramowitz and Stegun formula.

    Args:
        x: Input array.

    Returns:
        Approximate erf(x).
    """
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    return sign * (1.0 - poly * np.exp(-x * x))


def precision_at_k(
    scores: np.ndarray, labels: np.ndarray, k: int
) -> float:
    """Compute precision at k for anomaly detection.

    Ranks time steps by anomaly score and checks how many of the top-k
    are true anomalies.

    Args:
        scores: Anomaly scores of shape (n,).
        labels: Binary ground truth labels (1 = anomaly) of shape (n,).
        k: Number of top-scored items to evaluate.

    Returns:
        Precision@k value in [0, 1].
    """
    if k <= 0 or len(scores) == 0:
        return 0.0

    k = min(k, len(scores))
    top_k_idx = np.argsort(scores)[-k:]
    return float(np.mean(labels[top_k_idx]))


def recall_at_k(
    scores: np.ndarray, labels: np.ndarray, k: int
) -> float:
    """Compute recall at k for anomaly detection.

    Args:
        scores: Anomaly scores of shape (n,).
        labels: Binary labels (1 = anomaly) of shape (n,).
        k: Number of top-scored items.

    Returns:
        Recall@k value in [0, 1].
    """
    total_anomalies = labels.sum()
    if total_anomalies == 0 or k <= 0:
        return 0.0

    k = min(k, len(scores))
    top_k_idx = np.argsort(scores)[-k:]
    return float(labels[top_k_idx].sum() / total_anomalies)


def f1_score(precision: float, recall: float) -> float:
    """Compute F1 score from precision and recall.

    Args:
        precision: Precision value.
        recall: Recall value.

    Returns:
        F1 score.
    """
    if precision + recall < 1e-10:
        return 0.0
    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Forecasting metrics
    pred = rng.normal(0, 1, 100)
    target = pred + rng.normal(0, 0.3, 100)
    train = rng.normal(0, 1, 500)

    print("=== Forecasting Metrics ===")
    print(f"MAE:  {mae(pred, target):.4f}")
    print(f"RMSE: {rmse(pred, target):.4f}")
    print(f"MASE: {mase(pred, target, train, seasonality=1):.4f}")

    std = np.full_like(pred, 0.5)
    print(f"CRPS: {crps_gaussian(pred, std, target):.4f}")

    # Anomaly detection metrics
    print("\n=== Anomaly Detection Metrics ===")
    scores = rng.random(1000)
    labels = np.zeros(1000, dtype=int)
    labels[rng.choice(1000, 20, replace=False)] = 1
    # Boost scores for some true anomalies
    labels_idx = np.where(labels == 1)[0]
    scores[labels_idx[:15]] += 0.5

    for k in [10, 20, 50]:
        p = precision_at_k(scores, labels, k)
        r = recall_at_k(scores, labels, k)
        f1 = f1_score(p, r)
        print(f"k={k:3d}: P@k={p:.3f}, R@k={r:.3f}, F1={f1:.3f}")
