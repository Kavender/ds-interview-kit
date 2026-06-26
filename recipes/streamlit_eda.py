"""Generic EDA Streamlit app. Run with: streamlit run recipes/streamlit_eda.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import io
import pandas as pd
import plotly.express as px
import streamlit as st

from eda import (
    get_config_for_view,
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
    upload = st.file_uploader("Upload CSV, Parquet, JSON, or Excel", type=["csv", "parquet", "json", "xlsx", "xls"])
    view_name = st.text_input("Dataset view name (optional)", value="custom_default")

df: pd.DataFrame | None = None
if upload is not None:
    if upload.name.endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(upload.read()))
    elif upload.name.endswith(".json"):
        df = pd.read_json(upload)
    elif upload.name.endswith((".xlsx", ".xls")):
        excel_bytes = io.BytesIO(upload.read())
        sheet_names = pd.ExcelFile(excel_bytes).sheet_names
        with st.sidebar:
            sheet = st.selectbox("Sheet", sheet_names)
        excel_bytes.seek(0)
        df = pd.read_excel(excel_bytes, sheet_name=sheet)
    else:
        df = pd.read_csv(upload)

if df is None:
    st.info("Upload a CSV, Parquet, JSON, or Excel file to get started.")
    st.stop()

cfg = get_config_for_view(view_name)
st.caption(f"Dataset: **{cfg.label}** — {len(df):,} rows × {len(df.columns)} cols")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_review, tab_bucket, tab_corr = st.tabs([
    "Dataset Review", "Time Series", "Correlation",
])

# ── Tab 1: Dataset Review ─────────────────────────────────────────────────────
with tab_review:
    st.subheader("Summary Statistics")
    display_cols = [c for c in (cfg.default_display_cols or list(df.columns)) if c in df.columns]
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

# ── Tab 2: Time Series ───────────────────────────────────────────────────────
with tab_bucket:
    st.subheader("Time Series Aggregation")
    date_candidates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not date_candidates:
        def _looks_like_dates(series: pd.Series) -> bool:
            if not pd.api.types.is_string_dtype(series) and series.dtype != object:
                return False
            non_null = series.dropna()
            if len(non_null) == 0:
                return False
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pd.to_datetime(non_null, errors="coerce").notna().mean() > 0.8
        date_candidates = [c for c in df.columns if _looks_like_dates(df[c])]

    if not date_candidates:
        st.warning("No datetime column detected. Convert a column to datetime first.")
    else:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            st.warning("No numeric columns found — cannot bucket a metric.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            date_col = c1.selectbox("Date column", date_candidates)
            metric_col = c2.selectbox("Metric column", numeric_cols)
            granularity = c3.selectbox(
                "Granularity",
                options=["D", "W", "M", "Q", "Y"],
                format_func=lambda x: {"D": "Day", "W": "Week", "M": "Month", "Q": "Quarter", "Y": "Year"}[x],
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
        if pairs.empty:
            st.info("No finite correlation pairs found.")
        else:
            st.dataframe(pairs.style.background_gradient(subset=["correlation"], cmap="RdBu_r"), use_container_width=True)
