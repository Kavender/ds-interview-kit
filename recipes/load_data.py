"""Multi-source data loading with basic validation. Copy and adapt."""
import pandas as pd
from pathlib import Path


def load(path: str | Path, **kwargs) -> pd.DataFrame:
    path = Path(path)
    readers = {
        ".csv": pd.read_csv,
        ".json": pd.read_json,
        ".parquet": pd.read_parquet,
        ".xlsx": pd.read_excel,
    }
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported format: {path.suffix}")
    df = reader(path, **kwargs)
    _report(df, path.name)
    return df


def load_multi(paths: list[str | Path], **kwargs) -> pd.DataFrame:
    """Load and concatenate multiple files of the same schema."""
    frames = [load(p, **kwargs) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    print(f"Combined: {len(df):,} rows from {len(frames)} files")
    return df


def _report(df: pd.DataFrame, name: str) -> None:
    print(f"\n--- {name} ---")
    print(f"Shape : {df.shape}")
    print(f"Dtypes:\n{df.dtypes.value_counts().to_string()}")
    null_counts = df.isnull().sum()
    if null_counts.any():
        print(f"Nulls :\n{null_counts[null_counts > 0].to_string()}")
    print(f"Sample:\n{df.head(2).to_string()}\n")
