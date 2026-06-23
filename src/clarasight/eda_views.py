import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame of columns that have at least one null, with counts and %."""
    if df.empty:
        return pd.DataFrame(columns=["missing_count", "missing_pct"])
    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0]
    result = pd.DataFrame({
        "missing_count": null_counts,
        "missing_pct": (null_counts / len(df) * 100).round(2),
    })
    return result.sort_values("missing_pct", ascending=False)


def distribution_figures(df: pd.DataFrame) -> dict[str, go.Figure]:
    """Return a {col_name: Figure} dict — histograms for numeric, bar for categorical."""
    figs: dict[str, go.Figure] = {}
    for col in df.select_dtypes(include="number").columns:
        figs[col] = px.histogram(df, x=col, title=f"Distribution: {col}", nbins=40)
    for col in df.select_dtypes(include=["object", "category"]).columns:
        counts = df[col].value_counts().reset_index()
        counts.columns = [col, "count"]
        figs[col] = px.bar(counts, x=col, y="count", title=f"Distribution: {col}")
    return figs


def bucket_period_series(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    granularity: str,
    agg_func: str,
) -> pd.DataFrame:
    """Resample a metric column to a coarser time granularity.

    granularity: pandas offset alias — 'D', 'W', 'ME', 'QE', 'YE'
    agg_func: 'sum' | 'mean' | 'count' | 'min' | 'max'
    """
    ts = df[[date_col, metric_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col])
    ts = ts.set_index(date_col).sort_index()
    resampled = ts[metric_col].resample(granularity).agg(agg_func).dropna()
    return resampled.reset_index()


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Return correlation matrix for numeric columns only."""
    return df.select_dtypes(include="number").corr(method=method)


def top_correlated_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Extract top N unique pairs by absolute correlation, excluding self-correlations."""
    if len(corr.columns) < 2:
        return pd.DataFrame(columns=["col_a", "col_b", "correlation"])
    pairs = (
        corr.where(~np.eye(len(corr), dtype=bool))
        .stack()
        .reset_index()
    )
    pairs.columns = ["col_a", "col_b", "correlation"]
    pairs = pairs[pairs["col_a"] < pairs["col_b"]].copy()
    pairs = pairs.dropna(subset=["correlation"])
    pairs["abs_corr"] = pairs["correlation"].abs()
    return (
        pairs.sort_values("abs_corr", ascending=False)
        .drop(columns="abs_corr")
        .head(n)
        .reset_index(drop=True)
    )
