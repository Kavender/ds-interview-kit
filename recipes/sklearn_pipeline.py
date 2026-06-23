"""Sklearn pipeline boilerplate. Adapt the estimator and column lists."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_classifier(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    num_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ])


def build_regressor(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    num_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ])


def evaluate_classifier(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
    print(f"CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return {"auc_mean": scores.mean(), "auc_std": scores.std()}


def evaluate_regressor(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
    mae = -cross_val_score(pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error")
    rmse = (-cross_val_score(pipeline, X, y, cv=cv, scoring="neg_root_mean_squared_error"))
    print(f"CV MAE: {mae.mean():.4f} ± {mae.std():.4f}")
    print(f"CV RMSE: {rmse.mean():.4f} ± {rmse.std():.4f}")
    return {"mae_mean": mae.mean(), "rmse_mean": rmse.mean()}


# --- Quick usage ---
if __name__ == "__main__":
    # Replace with actual data
    df = pd.read_csv("data/processed/train.csv")
    TARGET = "label"
    NUM_COLS = df.select_dtypes(include="number").columns.drop(TARGET).tolist()
    CAT_COLS = df.select_dtypes(include="object").columns.tolist()

    X, y = df[NUM_COLS + CAT_COLS], df[TARGET]
    pipeline = build_classifier(NUM_COLS, CAT_COLS)
    evaluate_classifier(pipeline, X, y)
    pipeline.fit(X, y)
