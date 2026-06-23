# EDA Streamlit App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a config-driven, multi-tab Streamlit EDA app covering dataset review, time-bucket analysis, and correlation exploration — runnable with a single `streamlit run` command.

**Architecture:** Config lives in a new `src/clarasight/eda_config.py` module (pure Python, testable) so it can be extended per dataset without touching the UI. Plot/analysis helpers live in `src/clarasight/eda_views.py` (pure pandas + plotly, no Streamlit imports) to keep them unit-testable. The Streamlit shell lives in `recipes/streamlit_eda.py` and is the only file that imports `streamlit`.

**Tech Stack:** Streamlit, Plotly Express, pandas (resample/corr), dataclasses, pytest

---

## Placement Decision

| Layer | File | Role |
|---|---|---|
| Config | `src/clarasight/eda_config.py` | DatasetConfig dataclass, registry, `get_config_for_view` |
| Analysis | `src/clarasight/eda_views.py` | Pure functions → plotly Figure / pd.DataFrame |
| App shell | `recipes/streamlit_eda.py` | Streamlit page, sidebar, tab routing |
| Tests | `tests/test_eda_config.py` | Config lookup logic |
| Tests | `tests/test_eda_views.py` | Analysis functions on toy DataFrames |

`recipes/` already holds all "run this directly" scripts (`eda.py`, `lgbm_train.py`, etc.) — the Streamlit app fits there. The reusable config + analysis helpers belong in `src/clarasight/` alongside `features.py` and `ingest.py`.

---

## Task 1: Add streamlit to dependencies

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add streamlit**

```
# requirements.txt — append after plotly line:
streamlit
```

- [ ] **Step 2: Install**

```bash
cd /Users/shisi/github_repo/clarasight-interview
.venv/bin/pip install streamlit
```

Expected: `Successfully installed streamlit-...`

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "deps: add streamlit for EDA app"
```

---

## Task 2: DatasetConfig module

**Files:**
- Create: `src/clarasight/eda_config.py`
- Create: `tests/test_eda_config.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_eda_config.py`:

```python
import pytest
from clarasight.eda_config import DatasetConfig, get_config_for_view, _DEFAULT_CUSTOM_CONFIG


def test_default_config_fields():
    assert _DEFAULT_CUSTOM_CONFIG.label == "Custom Dataset"
    assert _DEFAULT_CUSTOM_CONFIG.percentile_cols == []
    assert _DEFAULT_CUSTOM_CONFIG.default_display_cols == []


def test_known_view_returns_registered_config():
    from clarasight.eda_config import DATASET_CONFIG, DatasetConfig
    # register a test entry
    DATASET_CONFIG["test_view"] = DatasetConfig(
        label="Test",
        percentile_cols=["score"],
        default_display_cols=["id", "score"],
    )
    cfg = get_config_for_view("test_view")
    assert cfg.label == "Test"
    assert "score" in cfg.percentile_cols


def test_unknown_view_returns_default():
    cfg = get_config_for_view("nonexistent_view_xyz")
    assert cfg is _DEFAULT_CUSTOM_CONFIG


def test_custom_prefix_returns_default():
    cfg = get_config_for_view("custom_anything")
    assert cfg is _DEFAULT_CUSTOM_CONFIG
```

- [ ] **Step 2: Run to verify they fail**

```bash
cd /Users/shisi/github_repo/clarasight-interview
.venv/bin/pytest tests/test_eda_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'clarasight.eda_config'`

- [ ] **Step 3: Implement `eda_config.py`**

Create `src/clarasight/eda_config.py`:

```python
from dataclasses import dataclass, field


@dataclass
class DatasetConfig:
    label: str
    percentile_cols: list[str]
    default_display_cols: list[str]


DATASET_CONFIG: dict[str, DatasetConfig] = {}

_DEFAULT_CUSTOM_CONFIG = DatasetConfig(
    label="Custom Dataset",
    percentile_cols=[],
    default_display_cols=[],
)


def get_config_for_view(view_name: str) -> DatasetConfig:
    """Return config for a known dataset, or the generic default for unknown views."""
    return DATASET_CONFIG.get(view_name, _DEFAULT_CUSTOM_CONFIG)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_eda_config.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/clarasight/eda_config.py tests/test_eda_config.py
git commit -m "feat: add DatasetConfig module with registry and default fallback"
```

---

## Task 3: EDA analysis helpers (pure functions, no Streamlit)

**Files:**
- Create: `src/clarasight/eda_views.py`
- Create: `tests/test_eda_views.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_eda_views.py`:

```python
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pytest
from clarasight.eda_views import (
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
    # sparse col has 20/100 = 20% missing
    assert result.loc["sparse", "missing_pct"] == pytest.approx(20.0)


def test_missing_value_summary_excludes_complete_cols(sample_df):
    result = missing_value_summary(sample_df)
    assert "revenue" not in result.index  # no nulls in revenue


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
    assert len(result) < len(sample_df)  # weekly bucketed → fewer rows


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
    # diagonal must be 1.0
    for col in result.columns:
        assert result.loc[col, col] == pytest.approx(1.0)


def test_top_correlated_pairs_returns_sorted_pairs(sample_df):
    corr = correlation_matrix(sample_df, method="pearson")
    pairs = top_correlated_pairs(corr, n=5)
    assert isinstance(pairs, pd.DataFrame)
    assert "col_a" in pairs.columns
    assert "col_b" in pairs.columns
    assert "correlation" in pairs.columns
    # values should be in descending abs order
    abs_vals = pairs["correlation"].abs().tolist()
    assert abs_vals == sorted(abs_vals, reverse=True)
```

- [ ] **Step 2: Run to verify they fail**

```bash
.venv/bin/pytest tests/test_eda_views.py -v
```

Expected: `ImportError: cannot import name 'missing_value_summary' from 'clarasight.eda_views'`

- [ ] **Step 3: Implement `eda_views.py`**

Create `src/clarasight/eda_views.py`:

```python
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame of columns that have at least one null, with counts and %."""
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
    return resampled.reset_index().rename(columns={date_col: date_col})


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Return correlation matrix for numeric columns only."""
    return df.select_dtypes(include="number").corr(method=method)


def top_correlated_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Extract top N unique pairs by absolute correlation, excluding self-correlations."""
    pairs = (
        corr.where(~pd.DataFrame(
            [[i == j for j in range(len(corr.columns))] for i in range(len(corr.columns))],
            index=corr.index,
            columns=corr.columns,
        ))
        .stack()
        .reset_index()
    )
    pairs.columns = ["col_a", "col_b", "correlation"]
    # drop duplicate pairs (a,b) == (b,a)
    pairs = pairs[pairs["col_a"] < pairs["col_b"]].copy()
    pairs["abs_corr"] = pairs["correlation"].abs()
    return (
        pairs.sort_values("abs_corr", ascending=False)
        .drop(columns="abs_corr")
        .head(n)
        .reset_index(drop=True)
    )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_eda_views.py -v
```

Expected: all 8 tests pass

- [ ] **Step 5: Commit**

```bash
git add src/clarasight/eda_views.py tests/test_eda_views.py
git commit -m "feat: add EDA analysis helpers — missing values, distributions, bucket period, correlation"
```

---

## Task 4: Streamlit app shell

**Files:**
- Create: `recipes/streamlit_eda.py`

No unit tests for this file — Streamlit rendering is integration-tested by running the app manually.

- [ ] **Step 1: Create the app**

Create `recipes/streamlit_eda.py`:

```python
"""Generic EDA Streamlit app. Run with: streamlit run recipes/streamlit_eda.py"""
import io
import pandas as pd
import plotly.express as px
import streamlit as st

from clarasight.eda_config import get_config_for_view
from clarasight.eda_views import (
    bucket_period_series,
    correlation_matrix,
    distribution_figures,
    missing_value_summary,
    top_correlated_pairs,
)

st.set_page_config(page_title="EDA Explorer", layout="wide")
st.title("EDA Explorer")

# ── Sidebar: data source ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Data Source")
    upload = st.file_uploader("Upload CSV or Parquet", type=["csv", "parquet"])
    view_name = st.text_input("Dataset view name (optional)", value="custom_default")

df: pd.DataFrame | None = None
if upload is not None:
    if upload.name.endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(upload.read()))
    else:
        df = pd.read_csv(upload)

if df is None:
    st.info("Upload a CSV or Parquet file to get started.")
    st.stop()

cfg = get_config_for_view(view_name)
st.caption(f"Dataset: **{cfg.label}** — {len(df):,} rows × {len(df.columns)} cols")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_review, tab_bucket, tab_corr = st.tabs([
    "Dataset Review", "Bucket Period", "Correlation",
])

# ── Tab 1: Dataset Review ─────────────────────────────────────────────────────
with tab_review:
    st.subheader("Summary Statistics")
    display_cols = cfg.default_display_cols or list(df.columns)
    st.dataframe(df[display_cols].describe().T, use_container_width=True)

    st.subheader("Missing Values")
    missing = missing_value_summary(df)
    if missing.empty:
        st.success("No missing values.")
    else:
        col_tbl, col_chart = st.columns([1, 2])
        with col_tbl:
            st.dataframe(missing, use_container_width=True)
        with col_chart:
            fig = px.bar(
                missing.reset_index().rename(columns={"index": "column"}),
                x="column", y="missing_pct",
                labels={"missing_pct": "Missing %"},
                title="Missing value rate by column",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distributions")
    figs = distribution_figures(df)
    cols_per_row = 3
    col_names = list(figs.keys())
    for i in range(0, len(col_names), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j, col in enumerate(col_names[i : i + cols_per_row]):
            with row_cols[j]:
                st.plotly_chart(figs[col], use_container_width=True)

# ── Tab 2: Bucket Period ──────────────────────────────────────────────────────
with tab_bucket:
    st.subheader("Time-Series Bucketing")
    date_candidates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not date_candidates:
        # also accept object cols that look like dates
        date_candidates = [
            c for c in df.columns
            if df[c].dtype == object and pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.8
        ]

    if not date_candidates:
        st.warning("No datetime column detected. Convert a column to datetime first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        date_col = c1.selectbox("Date column", date_candidates)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        metric_col = c2.selectbox("Metric column", numeric_cols)
        granularity = c3.selectbox(
            "Granularity",
            options=["D", "W", "ME", "QE", "YE"],
            format_func=lambda x: {"D": "Day", "W": "Week", "ME": "Month", "QE": "Quarter", "YE": "Year"}[x],
            index=2,
        )
        agg_func = c4.selectbox("Aggregation", ["sum", "mean", "count", "min", "max"])

        bucketed = bucket_period_series(df, date_col, metric_col, granularity, agg_func)
        fig = px.line(
            bucketed, x=date_col, y=metric_col,
            title=f"{metric_col} by {granularity} ({agg_func})",
            markers=True,
        )
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Show bucketed data"):
            st.dataframe(bucketed, use_container_width=True)

# ── Tab 3: Correlation ────────────────────────────────────────────────────────
with tab_corr:
    st.subheader("Correlation Analysis")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    selected_cols = st.multiselect("Columns to include", numeric_cols, default=numeric_cols[:10])
    method = st.radio("Method", ["pearson", "spearman", "kendall"], horizontal=True)

    if len(selected_cols) < 2:
        st.info("Select at least 2 columns.")
    else:
        corr = correlation_matrix(df[selected_cols], method=method)
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            title=f"{method.capitalize()} Correlation Matrix",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Correlated Pairs")
        n_pairs = st.slider("Show top N pairs", min_value=3, max_value=20, value=10)
        pairs = top_correlated_pairs(corr, n=n_pairs)
        st.dataframe(pairs.style.background_gradient(subset=["correlation"], cmap="RdBu_r"), use_container_width=True)
```

- [ ] **Step 2: Smoke-test locally**

```bash
cd /Users/shisi/github_repo/clarasight-interview
PYTHONPATH=src .venv/bin/streamlit run recipes/streamlit_eda.py
```

Expected: browser opens at `http://localhost:8501`, shows "Upload a CSV or Parquet file to get started."

Upload any CSV (e.g. export from a notebook) and verify all three tabs render without errors.

- [ ] **Step 3: Commit**

```bash
git add recipes/streamlit_eda.py
git commit -m "feat: add EDA Streamlit app with dataset review, bucket period, and correlation tabs"
```

---

## Task 5: Add launch shortcut to run script

**Files:**
- Modify: `scripts/run.sh`

- [ ] **Step 1: Read current run.sh**

```bash
cat scripts/run.sh
```

- [ ] **Step 2: Add streamlit target**

Append to `scripts/run.sh`:

```bash
# EDA Explorer
eda-app)
  PYTHONPATH=src .venv/bin/streamlit run recipes/streamlit_eda.py
  ;;
```

Or if it's not a case statement, simply add:

```bash
alias eda-app="PYTHONPATH=src .venv/bin/streamlit run recipes/streamlit_eda.py"
```

- [ ] **Step 3: Commit**

```bash
git add scripts/run.sh
git commit -m "chore: add eda-app launch shortcut to run.sh"
```

---

## Summary

| What | Where | Why |
|---|---|---|
| `DatasetConfig` + registry | `src/clarasight/eda_config.py` | Reusable, testable, extendable per dataset |
| Analysis helpers | `src/clarasight/eda_views.py` | Pure functions, no Streamlit — easy to test and reuse in notebooks |
| Streamlit app | `recipes/streamlit_eda.py` | Follows existing recipes convention; single `streamlit run` entry point |
| Tests | `tests/test_eda_config.py`, `tests/test_eda_views.py` | Cover config dispatch + all analysis functions |

Run the app at any time with:

```bash
PYTHONPATH=src .venv/bin/streamlit run recipes/streamlit_eda.py
```
