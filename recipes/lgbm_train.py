"""LightGBM training with early stopping and feature importance. Often beats RF on tabular data."""
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def train_classifier(
    X: pd.DataFrame,
    y: pd.Series,
    cat_cols: list[str] | None = None,
    val_size: float = 0.2,
) -> lgb.Booster:
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=val_size, random_state=42, stratify=y)

    dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols or "auto")
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )
    print(f"Best iteration: {booster.best_iteration}, Val AUC: {booster.best_score['valid_0']['auc']:.4f}")
    return booster


def train_regressor(X: pd.DataFrame, y: pd.Series, val_size: float = 0.2) -> lgb.Booster:
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=val_size, random_state=42)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "verbose": -1,
        "seed": 42,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )
    return booster


def plot_importance(booster: lgb.Booster, top_n: int = 20) -> None:
    imp = pd.Series(
        booster.feature_importance(importance_type="gain"),
        index=booster.feature_name(),
    ).sort_values(ascending=True).tail(top_n)
    imp.plot(kind="barh", figsize=(8, 6), title=f"Top {top_n} Feature Importance (gain)")
    plt.tight_layout()
    plt.show()
