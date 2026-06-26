"""Multivariate attribution analysis. Three approaches: logistic regression, SHAP, and Markov chain.

Usage pattern:
  1. Logistic attribution  — when you have a feature matrix and a binary outcome
  2. SHAP attribution      — when you already have a trained model and want per-feature credit
  3. Markov attribution    — when you have ordered touchpoint sequences (user journeys)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Logistic regression attribution
#    Credit = standardised coefficient magnitude (direction-aware).
# ---------------------------------------------------------------------------

def logistic_attribution(
    X: pd.DataFrame,
    y: pd.Series,
    max_iter: int = 1000,
) -> pd.Series:
    """Return attribution scores (signed coefficient × feature std) for each column in X.

    Positive score → feature pushes toward conversion.
    Negative score → feature pushes away from conversion.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=max_iter, random_state=42)
    model.fit(X_scaled, y)
    scores = pd.Series(model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
    return scores


# ---------------------------------------------------------------------------
# 2. SHAP attribution
#    Works with any trained model (LightGBM, sklearn, XGBoost, etc.).
# ---------------------------------------------------------------------------

def shap_attribution(model, X: pd.DataFrame, max_display: int = 20) -> pd.DataFrame:
    """Return mean absolute SHAP values per feature.

    Requires: pip install shap
    `model` can be any fitted tree-based or sklearn-compatible model.
    Returns a DataFrame with columns ['feature', 'mean_abs_shap'] sorted descending.
    """
    import shap

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    # shap_values.values shape: (n_samples, n_features) or (n_samples, n_features, n_classes)
    vals = shap_values.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]  # binary: take class-1 SHAP values

    mean_abs = np.abs(vals).mean(axis=0)
    result = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})
    return result.sort_values("mean_abs_shap", ascending=False).head(max_display).reset_index(drop=True)


def shap_waterfall(model, X: pd.DataFrame, row: int = 0) -> None:
    """Waterfall plot for a single prediction — shows per-feature push up/down."""
    import shap

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    shap.plots.waterfall(shap_values[row])


# ---------------------------------------------------------------------------
# 3. Markov chain attribution
#    Input: one row per user journey step (user_id, step order, channel, converted).
#    Algorithm: removal effect — how much does conversion drop when channel C is removed?
# ---------------------------------------------------------------------------

def markov_attribution(
    df: pd.DataFrame,
    user_col: str,
    channel_col: str,
    outcome_col: str,
    conversion_value: int | str = 1,
) -> pd.Series:
    """Markov chain attribution via removal effect.

    Args:
        df: Long-format DataFrame sorted by user and step order.
        user_col: Column identifying each user/journey.
        channel_col: Column with the touchpoint/channel name.
        outcome_col: Column indicating whether the journey converted (binary).
        conversion_value: Value in outcome_col that means "converted".

    Returns:
        Series of attribution scores (fractional credit) per channel, sums to 1.
    """
    paths = _build_paths(df, user_col, channel_col, outcome_col, conversion_value)
    transition_matrix, states = _build_transition_matrix(paths)
    baseline_conv = _conversion_rate(transition_matrix, states)

    channels = [s for s in states if s not in ("(start)", "(conv)", "(null)")]
    removal_effects = {}
    for ch in channels:
        tm_removed = _remove_channel(transition_matrix, states, ch)
        conv_removed = _conversion_rate(tm_removed, states)
        removal_effects[ch] = max(baseline_conv - conv_removed, 0.0)

    total = sum(removal_effects.values())
    if total == 0:
        return pd.Series({ch: 1 / len(channels) for ch in channels})

    scores = pd.Series({ch: v / total for ch, v in removal_effects.items()})
    return scores.sort_values(ascending=False)


def _build_paths(df, user_col, channel_col, outcome_col, conversion_value):
    paths = []
    for user_id, group in df.groupby(user_col):
        channels = list(group[channel_col])
        converted = (group[outcome_col] == conversion_value).any()
        paths.append((channels, converted))
    return paths


def _build_transition_matrix(paths):
    counts: dict[tuple[str, str], int] = {}

    for channels, converted in paths:
        journey = ["(start)"] + channels + ["(conv)" if converted else "(null)"]
        for i in range(len(journey) - 1):
            pair = (journey[i], journey[i + 1])
            counts[pair] = counts.get(pair, 0) + 1

    states = list({s for pair in counts for s in pair})
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    matrix = np.zeros((n, n))

    for (src, dst), cnt in counts.items():
        matrix[idx[src], idx[dst]] += cnt

    # Row-normalise (absorbing states stay as zero rows)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix = matrix / row_sums

    return matrix, states


def _conversion_rate(matrix, states, max_steps: int = 1000) -> float:
    idx = {s: i for i, s in enumerate(states)}
    start_i = idx["(start)"]
    conv_i = idx["(conv)"]
    null_i = idx["(null)"]

    # Walk the chain until probability mass absorbs into (conv) or (null)
    state_vec = np.zeros(len(states))
    state_vec[start_i] = 1.0
    absorbed = {conv_i, null_i}

    for _ in range(max_steps):
        new_vec = state_vec @ matrix
        # Re-inject absorbed mass back (absorbing states don't redistribute)
        new_vec[conv_i] += state_vec[conv_i]
        new_vec[null_i] += state_vec[null_i]
        if np.allclose(new_vec, state_vec, atol=1e-6):
            break
        state_vec = new_vec

    return float(state_vec[conv_i])


def _remove_channel(matrix, states, channel):
    idx = {s: i for i, s in enumerate(states)}
    ch_i = idx[channel]
    m = matrix.copy()
    # Redirect all transitions through this channel to (null)
    null_i = idx["(null)"]
    for i in range(len(states)):
        if m[i, ch_i] > 0:
            m[i, null_i] += m[i, ch_i]
            m[i, ch_i] = 0.0
    m[ch_i, :] = 0.0
    m[ch_i, null_i] = 1.0
    return m


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_attribution(scores: pd.Series, title: str = "Channel Attribution") -> None:
    """Horizontal bar chart of attribution scores (works with any of the three methods)."""
    fig, ax = plt.subplots(figsize=(8, max(3, len(scores) * 0.4)))
    colors = ["#d73027" if v < 0 else "#4575b4" for v in scores.values]
    scores.sort_values().plot(kind="barh", ax=ax, color=colors)
    ax.set_title(title)
    ax.set_xlabel("Attribution Score")
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Quick usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # --- Logistic attribution example ---
    df = pd.read_csv("data/processed/train.csv")
    TARGET = "converted"
    FEATURES = [c for c in df.columns if c != TARGET]

    scores = logistic_attribution(df[FEATURES], df[TARGET])
    print(scores)
    plot_attribution(scores, title="Logistic Attribution")

    # --- Markov chain attribution example ---
    # journey_df columns: user_id, channel, converted (0/1)
    # journey_df = pd.read_csv("data/processed/journeys.csv")
    # markov_scores = markov_attribution(journey_df, "user_id", "channel", "converted")
    # print(markov_scores)
    # plot_attribution(markov_scores, title="Markov Chain Attribution")
