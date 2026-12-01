"""Split integrity checks, kept lightweight for data preparation and tests."""
import pandas as pd


def assert_no_group_overlap(train: pd.DataFrame, test: pd.DataFrame, group: str = "neo_reference_id") -> None:
    overlap = set(train[group].dropna().astype(str)) & set(test[group].dropna().astype(str))
    if overlap:
        raise AssertionError(f"Asteroid groups overlap across split: {len(overlap)}")
