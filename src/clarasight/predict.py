"""Inference entrypoint."""
import pandas as pd
from pathlib import Path
from .model import load


def predict(input_path: str | Path, model_path: str | Path) -> pd.DataFrame:
    pipeline = load(model_path)
    df = pd.read_csv(input_path)
    preds = pipeline.predict(df)
    proba = pipeline.predict_proba(df)[:, 1] if hasattr(pipeline, "predict_proba") else None
    result = df.copy()
    result["prediction"] = preds
    if proba is not None:
        result["probability"] = proba
    return result
