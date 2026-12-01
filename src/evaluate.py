"""Create PR, calibration, confusion-matrix, and permutation-importance reports."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import PrecisionRecallDisplay, ConfusionMatrixDisplay, precision_score, recall_score

from .features import LABEL, engineer


def evaluate(data_path: Path, model_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = model_path.parent / "grouped_test_rows.parquet"
    frame = engineer(pd.read_parquet(test_path if test_path.exists() else data_path)).dropna(subset=[LABEL]).copy()
    artifact = joblib.load(model_path)
    X, y = frame[artifact["features"]], frame[LABEL].astype(int)
    model, threshold = artifact["model"], artifact["threshold"]
    probability = model.predict_proba(X)[:, 1]
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y, probability, ax=ax)
    ax.axvline(.95, color="gray", linestyle="--", label="target recall")
    chosen = probability >= threshold
    ax.scatter([recall_score(y, chosen, zero_division=0)],
               [precision_score(y, chosen, zero_division=0)], label=f"chosen threshold={threshold:.3f}")
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir / "precision_recall.png", dpi=160); plt.close(fig)
    observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1], "--", color="gray"); ax.plot(predicted, observed, marker="o")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", title="Calibration")
    fig.tight_layout(); fig.savefig(out_dir / "calibration.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(); ConfusionMatrixDisplay.from_predictions(y, probability >= threshold, ax=ax)
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=160); plt.close(fig)
    pi = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1)
    importance = pd.DataFrame({"feature": X.columns, "importance_mean": pi.importances_mean,
                               "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    importance.to_csv(out_dir / "permutation_importance.csv", index=False)
    print(f"Wrote evaluation artifacts to {out_dir}. Feature importance can be biased by NASA's label definition.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/neos.parquet"))
    parser.add_argument("--model", type=Path, default=Path("models/model_C.joblib"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(); evaluate(args.data, args.model, args.out_dir)


if __name__ == "__main__": main()
