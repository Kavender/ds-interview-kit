"""End-to-end recipe test using:
  - scikit-learn/churn-prediction (HuggingFace) → tests load, EDA, feature_eng,
                                                   predictive_model, production_pipeline, evaluate
  - Synthetic journey data                       → tests attribution (logistic + markov)

Run: uv run python scripts/test_recipes.py
"""
import sys
from pathlib import Path

# Make recipes importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Step 0: Download & save the churn dataset
# ---------------------------------------------------------------------------

def download_churn() -> pd.DataFrame:
    print("\n=== Step 0: Download churn dataset ===")
    from datasets import load_dataset

    ds = load_dataset("scikit-learn/churn-prediction", split="train")
    df = ds.to_pandas()

    # Fix TotalCharges (arrives as string with occasional spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["customerID"])

    out = Path("data/raw/churn.csv")
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows → {out}")
    return df


# ---------------------------------------------------------------------------
# Step 1: Load
# ---------------------------------------------------------------------------

def step_load() -> pd.DataFrame:
    print("\n=== Step 1: Load ===")
    from recipes.load_data import load
    df = load("data/raw/churn.csv")
    print(f"Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Step 2: EDA snapshot
# ---------------------------------------------------------------------------

def step_eda(df: pd.DataFrame) -> None:
    print("\n=== Step 2: EDA ===")
    from recipes.eda import summary
    summary(df)


# ---------------------------------------------------------------------------
# Step 3: Feature engineering
# ---------------------------------------------------------------------------

def step_feature_eng(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    print("\n=== Step 3: Feature engineering ===")
    from recipes.feature_eng import fill_numeric, fill_categorical, frequency_encode

    TARGET = "Churn"
    NUM_COLS = df.select_dtypes(include="number").columns.drop(TARGET).tolist()
    CAT_COLS = df.select_dtypes(include="object").columns.tolist()

    df = fill_numeric(df)
    df = fill_categorical(df)
    df = frequency_encode(df, CAT_COLS)

    features = NUM_COLS + [f"{c}_freq" for c in CAT_COLS]
    X = df[features]
    y = df[TARGET]
    print(f"Features: {len(features)}  |  Target distribution:\n{y.value_counts()}")
    return X, y


# ---------------------------------------------------------------------------
# Step 4a: MLJAR model selection
# ---------------------------------------------------------------------------

def step_predictive_model(train_df: pd.DataFrame) -> object:
    print("\n=== Step 4a: Predictive model (MLJAR) ===")
    from recipes.predictive_model import compare

    automl, leaderboard = compare(
        train_df, target="Churn", task="classification",
        mode="Explain", results_path="models/automl_churn",
    )
    return automl


# ---------------------------------------------------------------------------
# Step 4b: Leaderboard + report path
# ---------------------------------------------------------------------------

def step_explain(automl) -> None:
    print("\n=== Step 4b: MLJAR explanation ===")
    from recipes.predictive_model import explain
    explain(automl)


# ---------------------------------------------------------------------------
# Step 5: Production pipeline (wrap best model)
# ---------------------------------------------------------------------------

def step_production_pipeline(df: pd.DataFrame) -> None:
    print("\n=== Step 5: Production pipeline ===")
    from recipes.production_pipeline import build_pipeline, fit_evaluate, save

    TARGET = "Churn"
    NUM_COLS = df.select_dtypes(include="number").columns.drop(TARGET).tolist()
    CAT_COLS = df.select_dtypes(include="object").columns.tolist()
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET]

    from sklearn.ensemble import GradientBoostingClassifier
    pipeline = build_pipeline(GradientBoostingClassifier(random_state=42), NUM_COLS, CAT_COLS)
    metrics = fit_evaluate(pipeline, X, y, task="classification", cv=3)
    save(pipeline, "models/churn_production_pipeline")
    print(f"Metrics: {metrics}")


# ---------------------------------------------------------------------------
# Step 6: Evaluate on held-out test set
# ---------------------------------------------------------------------------

def step_evaluate(automl, test_df: pd.DataFrame) -> None:
    print("\n=== Step 6: Evaluate ===")
    from recipes.evaluate import eval_classifier

    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"]
    y_pred = automl.predict(X_test)
    y_prob = automl.predict_proba(X_test)[:, 1]
    metrics = eval_classifier(y_test, y_pred, y_prob)
    print(metrics)


# ---------------------------------------------------------------------------
# Step 7: Attribution — logistic on churn features
# ---------------------------------------------------------------------------

def step_logistic_attribution(X: pd.DataFrame, y: pd.Series) -> None:
    print("\n=== Step 7a: Logistic attribution ===")
    from recipes.attribution import logistic_attribution
    scores = logistic_attribution(X, y)
    print(scores.head(10))


# ---------------------------------------------------------------------------
# Step 8: Attribution — Markov chain on synthetic journey data
# ---------------------------------------------------------------------------

def generate_journey_data(n_users: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Synthetic multi-touch marketing journeys.

    Channels: email, paid_search, social, organic, direct
    Users with more high-intent channels (paid_search, direct) convert more.
    """
    rng = np.random.default_rng(seed)
    channels = ["email", "paid_search", "social", "organic", "direct"]
    # higher weight → more likely to appear in a journey
    channel_weights = [0.25, 0.20, 0.20, 0.20, 0.15]
    # conversion lift per channel
    channel_lift = {"email": 0.10, "paid_search": 0.25, "social": 0.08, "organic": 0.12, "direct": 0.30}

    rows = []
    for user_id in range(n_users):
        n_touches = rng.integers(1, 6)
        path = rng.choice(channels, size=n_touches, p=channel_weights).tolist()
        base_prob = 0.10
        conv_prob = min(base_prob + sum(channel_lift[c] for c in set(path)) * 0.5, 0.95)
        converted = int(rng.random() < conv_prob)
        for step, ch in enumerate(path):
            rows.append({"user_id": user_id, "step": step, "channel": ch, "converted": converted})

    return pd.DataFrame(rows)


def step_markov_attribution() -> None:
    print("\n=== Step 7b: Markov chain attribution ===")
    from recipes.attribution import markov_attribution

    journey_df = generate_journey_data()
    out = Path("data/raw/synthetic_journeys.csv")
    journey_df.to_csv(out, index=False)
    print(f"Synthetic journeys: {journey_df['user_id'].nunique()} users, {len(journey_df)} touchpoints")
    print(f"Conversion rate: {journey_df.groupby('user_id')['converted'].first().mean():.1%}")

    scores = markov_attribution(journey_df, user_col="user_id", channel_col="channel", outcome_col="converted")
    print("\nMarkov attribution scores:")
    print(scores.to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    Path("models").mkdir(exist_ok=True)

    # Download once; subsequent runs reuse the CSV
    raw = Path("data/raw/churn.csv")
    if not raw.exists():
        download_churn()

    from sklearn.model_selection import train_test_split

    df = step_load()
    step_eda(df)

    # Hold out test set before AutoML sees any data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Churn"])

    X, y = step_feature_eng(train_df)

    try:
        import supervised  # noqa: F401
        automl = step_predictive_model(train_df)
        step_explain(automl)
        step_evaluate(automl, test_df)
    except ImportError:
        print("\n[skip] mljar-supervised not installed — skipping Steps 4a, 4b, 6")

    step_production_pipeline(df)
    step_logistic_attribution(X, y)
    step_markov_attribution()

    print("\n=== All steps complete ===")
