"""Predictive modelling with MLJAR AutoML. Covers model selection, explanation, and export.

Use this recipe when the question is "what predicts X?" (churn, LTV, lead score, etc.).
For "what caused X?", use attribution.py instead.

Task types: "classification" (binary/multi-class) | "regression"

Modes (pass to compare()):
  "Explain"  — fast, interpretable baselines + simple models. Use during exploration.
  "Perform"  — balanced speed/accuracy. Use for final model selection.
  "Compete"  — max performance, slower. Use when accuracy is the primary goal.

MLJAR auto-saves all models, reports, and SHAP plots to results_path/.
Open results_path/README.html in a browser for the full stakeholder report.

Requires: pip install mljar-supervised
"""
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ml_task(y: pd.Series, task: str) -> str:
    if task == "regression":
        return "regression"
    n_classes = y.nunique()
    return "binary_classification" if n_classes == 2 else "multiclass_classification"


# ---------------------------------------------------------------------------
# 1. Model comparison — MLJAR finds and ranks the best estimators
# ---------------------------------------------------------------------------

def compare(
    df: pd.DataFrame,
    target: str,
    task: str = "classification",
    mode: str = "Explain",
    results_path: str = "models/automl",
    eval_metric: str = "auto",
) -> tuple:
    """Run MLJAR AutoML. Returns (automl, leaderboard_df).

    Args:
        df: Full DataFrame including target column.
        target: Name of the outcome column.
        task: "classification" or "regression".
        mode: "Explain" | "Perform" | "Compete" — controls speed vs. accuracy trade-off.
        results_path: Directory where MLJAR saves models, reports, and SHAP plots.
        eval_metric: Metric to optimise. "auto" picks AUC for classification, RMSE for regression.

    Returns:
        (automl, leaderboard_df) — automl is a fitted AutoML object; call automl.predict(X) directly.
    """
    from supervised import AutoML

    X = df.drop(columns=[target])
    y = df[target]
    ml_task = _ml_task(y, task)

    metric = eval_metric
    if metric == "auto":
        metric = "auc" if task == "classification" else "rmse"

    automl = AutoML(
        mode=mode,
        ml_task=ml_task,
        eval_metric=metric,
        results_path=results_path,
        random_state=42,
        explain_level=2,  # generate SHAP plots in report
    )
    automl.fit(X, y)

    lb = automl.get_leaderboard()
    return automl, lb


# ---------------------------------------------------------------------------
# 2. Explain — leaderboard summary + HTML report path
# ---------------------------------------------------------------------------

def explain(automl, top_n: int = 10) -> pd.DataFrame:
    """Print model leaderboard and return it as a DataFrame.

    The full report (SHAP plots, decision trees, fairness metrics) is at:
        <results_path>/README.html  — open in a browser for stakeholder review.
    """
    lb = automl.get_leaderboard()
    display_cols = [c for c in ["name", "model_type", "metric_value", "train_time"] if c in lb.columns]
    summary = lb[display_cols].copy()
    if "metric_value" in summary.columns:
        summary["metric_value"] = pd.to_numeric(summary["metric_value"], errors="coerce").abs()
        summary = summary.sort_values("metric_value", ascending=False)
    summary = summary.head(top_n).reset_index(drop=True)
    print(summary.to_string(index=False))

    report_path = Path(automl._results_path) / "README.html"
    if report_path.exists():
        print(f"\nFull report (SHAP, feature importance, fairness): {report_path}")

    return summary


# ---------------------------------------------------------------------------
# 3. Predict on new data
# ---------------------------------------------------------------------------

def predict(automl, X: pd.DataFrame, task: str = "classification") -> pd.DataFrame:
    """Return predictions (and probabilities for classification) as a DataFrame.

    Returns columns: ['prediction'] for regression,
                     ['prediction', 'probability'] for classification.
    """
    preds = automl.predict(X)
    out = pd.DataFrame({"prediction": preds}, index=X.index)

    if task == "classification":
        proba = automl.predict_proba(X)
        if proba.shape[1] == 2:
            out["probability"] = proba[:, 1]
        else:
            for i in range(proba.shape[1]):
                out[f"probability_class_{i}"] = proba[:, i]

    return out


# ---------------------------------------------------------------------------
# 4. Save / load
#    MLJAR saves everything automatically to results_path during fit().
#    Loading is just pointing a new AutoML instance at the same directory.
# ---------------------------------------------------------------------------

def save(automl) -> Path:
    """Return the results_path where MLJAR already saved all models and reports."""
    path = Path(automl._results_path)
    print(f"Models + report already saved → {path}")
    return path


def load(results_path: str):
    """Load a previously fitted AutoML from its results directory."""
    from supervised import AutoML
    automl = AutoML(results_path=results_path)
    automl.load(results_path)
    return automl


# ---------------------------------------------------------------------------
# Quick usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("data/processed/train.csv")
    TARGET = "churned"
    TASK = "classification"

    # Hold out test set BEFORE AutoML sees any data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,
                                         stratify=df[TARGET] if TASK == "classification" else None)

    # 1. Find best model (Explain → fast; swap to Perform/Compete for production)
    automl, leaderboard = compare(train_df, target=TARGET, task=TASK, mode="Explain")

    # 2. Leaderboard + report path
    importance = explain(automl)

    # 3. Evaluate on held-out test
    X_test = test_df.drop(columns=[TARGET])
    preds = predict(automl, X_test, task=TASK)
    print(preds.head())

    # 4. Report the save path (MLJAR already persisted everything)
    save(automl)
