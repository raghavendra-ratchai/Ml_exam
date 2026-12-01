"""Load and check the dataset in data/data.csv."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data.csv"
TARGET = "passed"


def load_data(path=DATA_PATH):
    """Read the CSV and return (features, target)."""
    df = pd.read_csv(path)

    if df.isnull().values.any():
        raise ValueError(f"{path} contains missing values")
    if TARGET not in df.columns:
        raise ValueError(f"{path} has no '{TARGET}' column")

    return df.drop(columns=[TARGET]), df[TARGET]


def main():
    X, y = load_data()
    print(f"Rows: {len(X)}, features: {list(X.columns)}")
    print(f"Passed: {int(y.sum())}, failed: {int((y == 0).sum())}")
    print(X.describe().round(2))


if __name__ == "__main__":
    main()
