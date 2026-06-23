"""Train and evaluate. Replace estimator with whatever the task needs."""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def train(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
    pipeline.fit(X, y)
    return {"cv_auc_mean": scores.mean(), "cv_auc_std": scores.std()}


def save(pipeline: Pipeline, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"Model saved to {path}")


def load(path: str | Path) -> Pipeline:
    return joblib.load(path)
