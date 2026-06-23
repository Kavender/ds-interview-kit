import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pytest
from clarasight.eda.views import (
    missing_value_summary,
    distribution_figures,
    bucket_period_series,
    correlation_matrix,
    top_correlated_pairs,
)


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "date": dates,
        "revenue": rng.normal(100, 15, n),
        "clicks": rng.integers(50, 200, n),
        "category": rng.choice(["A", "B", "C"], n),
        "sparse": [None if i % 5 == 0 else float(i) for i in range(n)],
    })


def test_missing_value_summary_returns_dataframe(sample_df):
    result = missing_value_summary(sample_df)
    assert isinstance(result, pd.DataFrame)
    assert "missing_pct" in result.columns
    assert "missing_count" in result.columns
    assert result.loc["sparse", "missing_pct"] == pytest.approx(20.0)


def test_missing_value_summary_excludes_complete_cols(sample_df):
    result = missing_value_summary(sample_df)
    assert "revenue" not in result.index


def test_distribution_figures_returns_dict_of_figures(sample_df):
    figs = distribution_figures(sample_df)
    assert isinstance(figs, dict)
    assert len(figs) > 0
    for fig in figs.values():
        assert isinstance(fig, go.Figure)


def test_bucket_period_series_resamples_correctly(sample_df):
    result = bucket_period_series(
        df=sample_df,
        date_col="date",
        metric_col="revenue",
        granularity="W",
        agg_func="sum",
    )
    assert isinstance(result, pd.DataFrame)
    assert "date" in result.columns
    assert "revenue" in result.columns
    assert len(result) < len(sample_df)


def test_bucket_period_series_supports_mean_agg(sample_df):
    result = bucket_period_series(
        df=sample_df,
        date_col="date",
        metric_col="clicks",
        granularity="ME",
        agg_func="mean",
    )
    assert result["clicks"].notna().all()


def test_correlation_matrix_returns_dataframe(sample_df):
    result = correlation_matrix(sample_df, method="pearson")
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]
    for col in result.columns:
        assert result.loc[col, col] == pytest.approx(1.0)


def test_top_correlated_pairs_returns_sorted_pairs(sample_df):
    corr = correlation_matrix(sample_df, method="pearson")
    pairs = top_correlated_pairs(corr, n=5)
    assert isinstance(pairs, pd.DataFrame)
    assert "col_a" in pairs.columns
    assert "col_b" in pairs.columns
    assert "correlation" in pairs.columns
    abs_vals = pairs["correlation"].abs().tolist()
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_missing_value_summary_on_empty_df():
    result = missing_value_summary(pd.DataFrame())
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_missing_value_summary_on_complete_df(sample_df):
    complete = sample_df.dropna()
    result = missing_value_summary(complete)
    assert len(result) == 0


def test_top_correlated_pairs_single_column(sample_df):
    corr = correlation_matrix(sample_df[["revenue"]])
    pairs = top_correlated_pairs(corr, n=5)
    assert isinstance(pairs, pd.DataFrame)
    assert len(pairs) == 0


def test_top_correlated_pairs_n_larger_than_pairs(sample_df):
    # only 2 numeric cols → only 1 unique pair
    corr = correlation_matrix(sample_df[["revenue", "clicks"]])
    pairs = top_correlated_pairs(corr, n=100)
    assert len(pairs) == 1  # only one unique pair possible


def test_top_correlated_pairs_dedup_invariant(sample_df):
    corr = correlation_matrix(sample_df, method="pearson")
    pairs = top_correlated_pairs(corr, n=10)
    assert (pairs["col_a"] < pairs["col_b"]).all()
