"""Predict hazard probabilities from a local parquet dataset or NeoWs cache."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .build_dataset import build
from .features import engineer
from .fetch_neows import fetch_range


def predict(frame: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    artifact = joblib.load(model_path)
    data = engineer(frame)
    data["hazard_probability"] = artifact["model"].predict_proba(data[artifact["features"]])[:, 1]
    data["predicted_hazard"] = data["hazard_probability"] >= artifact["threshold"]
    return data.sort_values("hazard_probability", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/model_C.joblib"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Local tidy parquet file")
    source.add_argument("--asteroid-id", help="NeoWs reference ID to filter in cached data")
    source.add_argument("--start", help="Start date for live NeoWs feed (requires --end)")
    parser.add_argument("--end", help="End date for live NeoWs feed")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.start:
        if not args.end: parser.error("--start requires --end")
        from datetime import date
        fetch_range(date.fromisoformat(args.start), date.fromisoformat(args.end), args.raw_dir)
        frame = build(args.raw_dir, Path("data/processed/predict.parquet"))
    elif args.asteroid_id:
        frame = pd.read_parquet(Path("data/processed/neos.parquet"))
        frame = frame[frame.neo_reference_id.astype(str) == str(args.asteroid_id)]
    else:
        frame = pd.read_parquet(args.data)
    result = predict(frame, args.model)
    print(result[[c for c in ("neo_reference_id", "name", "close_approach_date", "hazard_probability", "predicted_hazard") if c in result]].to_string(index=False))


if __name__ == "__main__": main()
