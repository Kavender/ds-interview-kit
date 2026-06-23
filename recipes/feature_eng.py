"""Feature engineering patterns. Pick what applies, delete the rest."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


# --- Time features ---
def add_time_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["day_of_week"] = dt.dt.dayofweek
    df["quarter"] = dt.dt.quarter
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    return df


# --- Lag / rolling features (time series) ---
def add_lag_features(df: pd.DataFrame, col: str, lags: list[int], group_col: str | None = None) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        if group_col:
            df[f"{col}_lag{lag}"] = df.groupby(group_col)[col].shift(lag)
        else:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, col: str, windows: list[int], group_col: str | None = None) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        if group_col:
            df[f"{col}_roll{w}_mean"] = df.groupby(group_col)[col].transform(lambda x: x.shift(1).rolling(w).mean())
            df[f"{col}_roll{w}_std"] = df.groupby(group_col)[col].transform(lambda x: x.shift(1).rolling(w).std())
        else:
            df[f"{col}_roll{w}_mean"] = df[col].shift(1).rolling(w).mean()
            df[f"{col}_roll{w}_std"] = df[col].shift(1).rolling(w).std()
    return df


# --- Missing values ---
def fill_numeric(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        fill_val = df[col].median() if strategy == "median" else df[col].mean()
        df[col] = df[col].fillna(fill_val)
    return df


def fill_categorical(df: pd.DataFrame, fill: str = "MISSING") -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(fill)
    return df


# --- Encoding ---
def label_encode(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df


def frequency_encode(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        freq = df[col].value_counts() / len(df)
        df[f"{col}_freq"] = df[col].map(freq)
    return df
