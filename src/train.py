"""Train and compare leakage-aware asteroid hazard classifiers."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier

from .features import LABEL, feature_columns, engineer
from .splits import assert_no_group_overlap

SEED = 42
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _make_model(kind: str):
    if kind == "dummy":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), DummyClassifier(strategy="prior"))
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))
    if kind == "forest":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(class_weight="balanced_subsample", n_estimators=400,
                                                    min_samples_leaf=2, n_jobs=-1, random_state=SEED))
    if kind == "boost":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             HistGradientBoostingClassifier(max_iter=200, l2_regularization=1,
                                                            random_state=SEED))
    raise ValueError(kind)


def _threshold_for_recall(y, probabilities, target: float) -> float:
    candidates = np.unique(np.r_[0.0, probabilities, 1.0])
    feasible = [(precision_score(y, probabilities >= threshold, zero_division=0), threshold)
                for threshold in candidates if recall_score(y, probabilities >= threshold, zero_division=0) >= target]
    return max(feasible, default=(0.0, 0.0), key=lambda item: (item[0], item[1]))[1]


def _metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {"recall": float(recall_score(y, prediction, zero_division=0)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "f2": float(fbeta_score(y, prediction, beta=2, zero_division=0)),
            "pr_auc": float(average_precision_score(y, probability)),
            "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
            "confusion_matrix": confusion_matrix(y, prediction).tolist()}


def run(data_path: Path, out_dir: Path, target_recall: float = .95) -> pd.DataFrame:
    frame = pd.read_parquet(data_path)
    frame = engineer(frame)
    frame = frame.dropna(subset=[LABEL, "neo_reference_id"]).copy()
    frame[LABEL] = frame[LABEL].astype(int)
    frame["neo_reference_id"] = frame["neo_reference_id"].astype(str)
    if frame["close_approach_date"].notna().any():
        span_days = (frame["close_approach_date"].max() - frame["close_approach_date"].min()).days
        if span_days < 365:
            raise ValueError(f"Training coverage is only {span_days} days; fetch at least 12 months of approach dates.")
    # Group holdout first, then validation groups selected only from the remaining training pool.
    holdout = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train_idx, test_idx = next(holdout.split(frame, frame[LABEL], groups=frame.neo_reference_id))
    trainval, test = frame.iloc[train_idx].copy(), frame.iloc[test_idx].copy()
    assert_no_group_overlap(trainval, test)
    val_split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED + 1)
    fit_idx, val_idx = next(val_split.split(trainval, trainval[LABEL], groups=trainval.neo_reference_id))
    fit, val = trainval.iloc[fit_idx].copy(), trainval.iloc[val_idx].copy()
    assert_no_group_overlap(fit, val)
    assert_no_group_overlap(fit, test)
    out_dir.mkdir(parents=True, exist_ok=True)
    test.to_parquet(out_dir / "grouped_test_rows.parquet", index=False)
    rows = []
    # Strict temporal robustness split; groups remain asteroid-disjoint as well.
    temporal = frame.dropna(subset=["close_approach_date"]).sort_values("close_approach_date")
    fit_cut, val_cut = temporal["close_approach_date"].quantile([.7, .85])
    time_fit = temporal[temporal.close_approach_date <= fit_cut]
    time_val = temporal[(temporal.close_approach_date > fit_cut) & (temporal.close_approach_date <= val_cut)]
    time_test = temporal[temporal.close_approach_date > val_cut]
    time_val = time_val[~time_val.neo_reference_id.isin(time_fit.neo_reference_id)]
    time_test = time_test[~time_test.neo_reference_id.isin(set(time_fit.neo_reference_id) | set(time_val.neo_reference_id))]
    time_train = pd.concat([time_fit, time_val])
    if (len(time_fit) and len(time_val) and len(time_test)
            and all(part[LABEL].nunique() == 2 for part in (time_fit, time_val, time_test))):
        assert_no_group_overlap(time_fit, time_val)
        assert_no_group_overlap(time_train, time_test)
    else:
        time_fit, time_val, time_train, time_test = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for mode in "ABC":
        columns = feature_columns(frame, mode)
        X_fit, y_fit = fit[columns], fit[LABEL]
        X_val, y_val = val[columns], val[LABEL]
        X_test, y_test = test[columns], test[LABEL]
        results = {}
        for kind in ("dummy", "logistic", "forest", "boost"):
            model = _make_model(kind)
            # RandomizedSearchCV optimizes average precision; folds preserve asteroid groups.
            if kind == "forest":
                search = RandomizedSearchCV(model, {
                    "randomforestclassifier__max_depth": [None, 8, 14, 22],
                    "randomforestclassifier__min_samples_leaf": [1, 2, 5, 10],
                    "randomforestclassifier__max_features": ["sqrt", .5, 1.0],
                }, n_iter=8, scoring="average_precision", cv=StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED),
                    random_state=SEED, n_jobs=-1, refit=True)
                search.fit(X_fit, y_fit, groups=fit.neo_reference_id)
                model = search.best_estimator_
                cv_ap_mean = float(search.cv_results_["mean_test_score"][search.best_index_])
                cv_ap_std = float(search.cv_results_["std_test_score"][search.best_index_])
            else:
                weights = y_fit.map({0: 1.0, 1: max(1.0, (y_fit == 0).sum() / max(1, (y_fit == 1).sum()))})
                model.fit(X_fit, y_fit, **({"histgradientboostingclassifier__sample_weight": weights} if kind == "boost" else {}))
                cv_ap_mean, cv_ap_std = np.nan, np.nan
            validation_prob = model.predict_proba(X_val)[:, 1]
            threshold = _threshold_for_recall(y_val, validation_prob, target_recall)
            test_prob = model.predict_proba(X_test)[:, 1]
            metric = _metrics(y_test, test_prob, threshold)
            results[kind] = {"model": model, "threshold": threshold, "metrics": metric}
            rows.append({"feature_set": mode, "model": kind, "threshold": threshold,
                         "cv_ap_mean": cv_ap_mean, "cv_ap_std": cv_ap_std, **metric})
        # Main shipped artifact is the tuned forest; threshold was fixed from validation only.
        chosen = results["forest"]
        if len(time_test):
            temporal_model = clone(chosen["model"])
            temporal_model.fit(time_fit[columns], time_fit[LABEL])
            temporal_val_probability = temporal_model.predict_proba(time_val[columns])[:, 1]
            temporal_threshold = _threshold_for_recall(time_val[LABEL], temporal_val_probability, target_recall)
            temporal_metrics = _metrics(time_test[LABEL], temporal_model.predict_proba(time_test[columns])[:, 1], temporal_threshold)
            rows.append({"feature_set": mode, "model": "forest_time_holdout", "threshold": temporal_threshold, **temporal_metrics})
        artifact = {"model": chosen["model"], "features": columns, "feature_set": mode,
                    "threshold": chosen["threshold"], "target_recall": target_recall, "seed": SEED}
        joblib.dump(artifact, out_dir / f"model_{mode}.joblib")
        # Save split-level reproducibility metadata and holdout results.
        with (out_dir / f"results_{mode}.json").open("w", encoding="utf-8") as stream:
            json.dump({k: {"threshold": v["threshold"], "metrics": v["metrics"]} for k, v in results.items()}, stream, indent=2)
    results_frame = pd.DataFrame(rows)
    results_frame.to_csv(out_dir / "results.csv", index=False)
    return results_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/neos.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--target-recall", type=float, default=.95)
    args = parser.parse_args()
    print(run(args.data, args.out_dir, args.target_recall).to_string(index=False))


if __name__ == "__main__":
    main()
