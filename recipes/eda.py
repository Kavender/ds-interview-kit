"""Quick EDA snapshot. Run once after loading data to understand the shape."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def summary(df: pd.DataFrame) -> None:
    print("=== Shape ===")
    print(df.shape)
    print("\n=== Dtypes ===")
    print(df.dtypes)
    print("\n=== Describe (numeric) ===")
    print(df.describe().T.to_string())
    print("\n=== Null % ===")
    null_pct = (df.isnull().mean() * 100).sort_values(ascending=False)
    print(null_pct[null_pct > 0].to_string())
    print("\n=== Cardinality (categorical) ===")
    for col in df.select_dtypes(include="object").columns:
        print(f"  {col}: {df[col].nunique()} unique — top 5: {df[col].value_counts().head(5).to_dict()}")


def plot_distributions(df: pd.DataFrame, max_cols: int = 12) -> None:
    num_cols = df.select_dtypes(include="number").columns[:max_cols]
    df[num_cols].hist(bins=30, figsize=(16, 10), layout=(-1, 4))
    plt.tight_layout()
    plt.show()


def plot_correlation(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include="number")
    mask = num_df.corr().abs() > 0.05  # hide near-zero noise
    plt.figure(figsize=(12, 10))
    sns.heatmap(num_df.corr(), mask=~mask, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.show()


def target_analysis(df: pd.DataFrame, target: str) -> None:
    print(f"\n=== Target: {target} ===")
    print(df[target].describe())
    if df[target].nunique() <= 10:
        print("\nClass distribution:")
        print(df[target].value_counts(normalize=True).to_string())
    plt.figure(figsize=(8, 4))
    if df[target].dtype == "object" or df[target].nunique() <= 10:
        df[target].value_counts().plot(kind="bar")
    else:
        df[target].hist(bins=40)
    plt.title(f"Target distribution: {target}")
    plt.tight_layout()
    plt.show()
