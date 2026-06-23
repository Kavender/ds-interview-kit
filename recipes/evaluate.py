"""Evaluation metrics for classification and regression. Import what you need."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    roc_auc_score,
)


# --- Classification ---
def eval_classifier(y_true, y_pred, y_prob=None) -> dict:
    print(classification_report(y_true, y_pred))
    metrics = {}
    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        metrics["auc"] = auc
        print(f"ROC AUC: {auc:.4f}")
    return metrics


def plot_classifier(y_true, y_prob, y_pred=None) -> None:
    fig, axes = plt.subplots(1, 3 if y_pred is not None else 2, figsize=(16, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[1])
    if y_pred is not None:
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=axes[2])
    plt.tight_layout()
    plt.show()


# --- Regression ---
def eval_regressor(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    metrics = {"mae": mae, "rmse": rmse, "mape_pct": mape}
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")
    return metrics


def plot_regressor(y_true, y_pred) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=10)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", label="perfect")
    axes[0].set(xlabel="Actual", ylabel="Predicted", title="Actual vs Predicted")
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    axes[1].hist(residuals, bins=50)
    axes[1].set(xlabel="Residual", title="Residual Distribution")
    plt.tight_layout()
    plt.show()
