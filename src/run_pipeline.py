"""Fetch 18 months of NeoWs feed data, flatten, train, and evaluate."""
from datetime import date, timedelta
from pathlib import Path

from .fetch_neows import fetch_range
from .build_dataset import build
from .train import run
from .evaluate import evaluate


def main() -> None:
    end = date.today()
    start = end - timedelta(days=548)
    fetch_range(start, end, Path("data/raw"))
    dataset = Path("data/processed/neos.parquet")
    frame = build(Path("data/raw"), dataset)
    positives = int(frame.get("is_potentially_hazardous_asteroid", []).sum()) if not frame.empty else 0
    if positives < 200:
        print(f"Only {positives} positive rows downloaded; extend the date range before treating scores as stable.")
    run(dataset, Path("models"))
    evaluate(dataset, Path("models/model_C.joblib"), Path("reports"))


if __name__ == "__main__": main()
