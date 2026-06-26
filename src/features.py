"""Feature engineering. Fill in project-specific transforms."""
import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.dayofweek
    df["quarter"] = dt.dt.quarter
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    return df


def fill_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    df = df.copy()
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        if strategy == "median":
            df[col] = df[col].fillna(df[col].median())
        elif strategy == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == "zero":
            df[col] = df[col].fillna(0)
    return df


def encode_categoricals(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=cols, drop_first=True)
