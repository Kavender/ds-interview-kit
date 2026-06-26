"""Production-ready sklearn Pipeline wrapper. Estimator-agnostic — pass any fitted or unfitted
estimator (from PyCaret, lgbm_train, or your own) to get a serialisable pipeline.

Use this recipe AFTER model selection (predictive_model.py / lgbm_train.py) to wrap the winner
in a preprocessing + estimator bundle that can be saved, versioned, and deployed.
"""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# 1. Preprocessor — reusable ColumnTransformer
# ---------------------------------------------------------------------------

def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Standard numeric (median impute → scale) + categorical (constant impute → OHE) preprocessor."""
    num_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols),
    ])


# ---------------------------------------------------------------------------
# 2. Pipeline builder — wraps any estimator
# ---------------------------------------------------------------------------

def build_pipeline(estimator, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Wrap any sklearn-compatible estimator in a preprocessing pipeline.

    Args:
        estimator: Any unfitted sklearn-compatible estimator
                   (e.g. the best model from PyCaret's compare_models,
                    a LightGBM sklearn wrapper, or a plain RandomForest).
        num_cols: Numeric feature columns to standardise.
        cat_cols: Categorical feature columns to one-hot encode.

    Returns:
        Unfitted Pipeline(preprocessor → estimator).
    """
    preprocessor = build_preprocessor(num_cols, cat_cols)
    return Pipeline([
        ("prep", preprocessor),
        ("model", estimator),
    ])


# ---------------------------------------------------------------------------
# 3. Fit + cross-validate
# ---------------------------------------------------------------------------

def fit_evaluate(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task: str = "classification",
    cv: int = 5,
) -> dict:
    """Fit the pipeline with cross-validation and return metric summary.

    Args:
        task: "classification" (reports AUC) or "regression" (reports MAE, RMSE).
    """
    if task == "classification":
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
        print(f"CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")
        pipeline.fit(X, y)
        return {"auc_mean": float(scores.mean()), "auc_std": float(scores.std())}
    elif task == "regression":
        mae = -cross_val_score(pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error")
        rmse = -cross_val_score(pipeline, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        print(f"CV MAE:  {mae.mean():.4f} ± {mae.std():.4f}")
        print(f"CV RMSE: {rmse.mean():.4f} ± {rmse.std():.4f}")
        pipeline.fit(X, y)
        return {"mae_mean": float(mae.mean()), "rmse_mean": float(rmse.mean())}
    else:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")


# ---------------------------------------------------------------------------
# 4. Persist
# ---------------------------------------------------------------------------

def save(pipeline: Pipeline, path: str) -> Path:
    """Serialise the fitted pipeline (preprocessing + model) to disk."""
    p = Path(path)
    if p.suffix not in (".pkl", ".joblib"):
        p = p.with_suffix(".pkl")
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, p)
    print(f"Pipeline saved → {p}")
    return p


def load(path: str) -> Pipeline:
    """Load a pipeline saved with save()."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Quick usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = pd.read_csv("data/processed/train.csv")
    TARGET = "label"
    NUM_COLS = df.select_dtypes(include="number").columns.drop(TARGET).tolist()
    CAT_COLS = df.select_dtypes(include="object").columns.tolist()
    X, y = df[NUM_COLS + CAT_COLS], df[TARGET]

    # Option A: bring your own estimator
    from sklearn.ensemble import GradientBoostingClassifier
    estimator = GradientBoostingClassifier(random_state=42)

    # Option B: use the best model from predictive_model.py
    # from recipes.predictive_model import compare
    # estimator, _ = compare(df, TARGET, task="classification")

    pipeline = build_pipeline(estimator, NUM_COLS, CAT_COLS)
    metrics = fit_evaluate(pipeline, X, y, task="classification")
    save(pipeline, "models/production_pipeline")
