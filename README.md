# Asteroid Threat Classifier

Python pipeline for predicting NASA NeoWs' `is_potentially_hazardous_asteroid` label from close approach feed records. Run `pip install -r requirements.txt`, set `NASA_API_KEY`, then run `make run`. The pipeline caches API responses in `data/raw/`, resumes by skipping valid cached windows, builds `data/processed/neos.parquet`, saves three model artifacts and metrics under `models/`, and writes diagnostic figures under `reports/`. It fetches the most recent 18 months. Extend coverage if there are fewer than 200 positive rows.

## Data and API behavior

`src/fetch_neows.py` requests inclusive windows of no more than seven days, retries HTTP 429 and 5xx responses with exponential backoff, honors numeric `Retry-After`, validates cache files, writes cache atomically, and sleeps between successful requests. Set `NASA_API_KEY` in the environment; the key is never stored in source or logs. `DEMO_KEY` can be set as the environment value, but NASA rate limits it heavily. A long initial download may take time. Interrupted downloads resume from cached windows.

Feed records are flattened to one row per `(neo_reference_id, close_approach_date)`. The parser also extracts optional `orbital_data` fields (including MOID) when present in a cached object. The downloader currently uses the feed endpoint only; it does not call the individual-object endpoint, and regular feed responses do not include `orbital_data`. Thus set A includes MOID only if orbital enrichment is added to the input records.

## Critical label leakage caveat

NASA's PHA definition is based on minimum orbit intersection distance (MOID ≤ 0.05 AU) and absolute magnitude H ≤ 22. H nearly determines the derived diameter estimates, and MOID directly encodes the orbital-distance condition. Therefore, set A (all numeric fields) and set B (without MOID, but with H and diameter) are diagnostic label-reconstruction comparisons, not realistic forecasts. A high score for either is expected and must not be presented as evidence that the model forecasts danger from independent observations. Set C removes H, diameter, and MOID; it uses approach geometry, velocity, sentry flag, and orbital elements when supplied. It is the most realistic feature set here, but remains a proxy trained on NASA's labels, and close approach records may be known only after orbit characterization. None of these models estimates impact probability or expected harm.

## Evaluation protocol

The primary split holds out asteroid IDs using `GroupShuffleSplit`; validation IDs are also distinct from fit and test IDs. A runtime assertion and a unit test enforce zero ID overlap. The forest search uses `StratifiedGroupKFold` and average precision; its selected search row records cross-validation mean and standard deviation in `cv_ap_mean` and `cv_ap_std`. The validation partition selects the threshold with the best precision among thresholds meeting the requested recall (default 0.95); that threshold is then held fixed for the grouped test metrics. Test metrics report recall, precision, F2, PR-AUC (average precision), ROC-AUC, and confusion matrix. A chronological train/validation/test robustness split reserves later approach dates for testing and removes any asteroid appearing across periods. At least 12 months of dates are required.

Class imbalance is handled with balanced logistic regression and random forest weights and inverse-frequency sample weights for gradient boosting. Dummy prior is included as a baseline. Search optimizes average precision, never accuracy. `src/evaluate.py` saves a precision-recall plot, calibration reliability curve, confusion matrix, and permutation importance. Permutation importance describes predictive association, not causal relevance. SHAP and probability calibration are not included in this initial version.

## Results

The pipeline was run on 2,607 approach rows from 2,155 asteroids, spanning 2025-06-01 through 2026-12-01, with 278 positive rows. The grouped test set contains 525 rows and 61 positives. The following are the random forest results; thresholds were chosen on the separate validation groups to target 0.95 recall, then held fixed for test evaluation:

| Feature set | Meaning in this run | Test recall | Test precision | Test PR-AUC |
|---|---|---:|---:|---:|
| A | Full feed feature set; MOID absent from feed | 0.984 | 0.392 | 0.629 |
| B | Excludes MOID; includes H and diameter | 0.984 | 0.392 | 0.629 |
| C | Excludes MOID, H, and all diameter fields | 0.934 | 0.147 | 0.344 |

The validation-selected thresholds were 0.266 for A/B and 0.056 for C. C did not reach the 0.95 recall target on the grouped test set. The forest CV average precision was 0.669 ± 0.068 for A/B and 0.311 ± 0.043 for C. A and B are identical here because the feed has no MOID or orbital fields; all-empty columns are excluded before fitting. A's leakage is from H and derived diameters in this run. Adding orbital enrichment would make A include MOID and would likely make its score even less realistic.

Chronological forest holdout results were: A/B recall 0.894, precision 0.420, PR-AUC 0.639; C recall 0.915, precision 0.172, PR-AUC 0.270. This later-date test uses its own earlier chronological fit/validation periods and does not overlap asteroid IDs. These are one-sample results and should not be treated as a calibrated operational forecast.

Results should be interpreted alongside test-set class counts and the date range. A threshold may fail to reach target recall on a test distribution shift even when validation met it; the test threshold is never retuned.

## Commands

```bash
python -m src.fetch_neows --start 2025-01-01 --end 2025-01-07
python -m src.build_dataset
python -m src.train --target-recall 0.95
python -m src.evaluate --model models/model_C.joblib
python -m src.predict --data data/processed/neos.parquet
python -m src.predict --start 2025-01-01 --end 2025-01-07
```

The asteroid ID prediction option filters IDs from the locally cached processed data. Tests: `make test`.
