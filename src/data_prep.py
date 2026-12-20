"""Step 1 - ingestion, validation, cleaning and the time-based split."""
import pandas as pd
from . import config as C

REQUIRED = ["trip_id", "date", "origin", "destination", "vehicle_type",
            "cargo_type", "distance_km", "weight_kg", "fare"]


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, f"Missing columns: {missing}"
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rules decided in Assignment 3 (Section 4). Returns a cleaned copy."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates()                       # 0 exact duplicates found
    df = df.drop_duplicates(subset="trip_id")       # 0 repeated IDs found
    # Invalid values would be removed; none exist, the filter documents the rule.
    df = df[(df["fare"] > 0) & (df["distance_km"] > 0)]
    df = df[df["weight_kg"].isna() | (df["weight_kg"] > 0)]
    # Outliers are KEPT: they are real long trips / heavy loads (see report).
    return df.sort_values("date").reset_index(drop=True)


def time_split(df: pd.DataFrame):
    train = df[df["date"] <= C.TRAIN_END].copy()
    val = df[(df["date"] > C.TRAIN_END) & (df["date"] <= C.VAL_END)].copy()
    test = df[df["date"] > C.VAL_END].copy()
    assert train["date"].max() < val["date"].min() <= val["date"].max() < test["date"].min()
    return train, val, test
