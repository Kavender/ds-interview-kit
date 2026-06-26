"""Data loading and validation. Adapt to match the actual data source."""
import pandas as pd
from pathlib import Path


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    _validate(df)
    return df


def load_json(path: str | Path) -> pd.DataFrame:
    df = pd.read_json(path)
    _validate(df)
    return df


def _validate(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Loaded dataframe is empty")
    print(f"Loaded {len(df):,} rows × {len(df.columns)} cols")
    print(f"Nulls:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
