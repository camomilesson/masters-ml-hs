# Geographic classification followed by retrieval

Use existing StreetCLIP embeddings and unchanged split v1 (6,396 training / 2,000 validation). No encoder extraction or official-test evaluation.

## Declared design

Fit k-means with 30 or 60 clusters on retained-training AEQD coordinates only (n_init=10, seed=20261211). Train StandardScaler + multinomial logistic regression from StreetCLIP features to those labels (C=1, lbfgs, max_iter=1000, tol=1e-4). Both scalers/classifiers and geographic clusters are fitted on training only. No classifier hyperparameter sweep; both fits converged.

At inference, predict top-1 or top-3 areas from the image features, then retrieve cosine neighbors within their union. Sweep k=1/3/5/10/20 and the same three coordinate aggregations: uniform mean, inverse-distance mean, inverse-distance geographic medoid. Do not probability-rerank candidates within the gate. If a candidate pool is smaller than requested k, use the actual available count, never retrieve outside the predicted areas. No such reduction was needed here.

These areas are prediction targets, not validation blocks. Output remains coordinates. Validation coordinates assign nearest-center labels for classification diagnostics only; they are never used to choose gates or retrieved points.

## Selected validation results

| Selection | Configuration | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---|---:|---:|---:|---:|---:|
| Unrestricted best median | k1_uniform_projected_mean | 89.9 | 195.3 | 31.65% | 41.80% | 51.50% |
| Unrestricted best mean | k10_inverse_distance_geographic_medoid | 101.6 | 163.6 | 25.30% | 36.20% | 49.75% |
| Hybrid best median | clusters60_top3_k5_inverse_distance_geographic_medoid | 58.9 | 147.7 | 32.15% | 46.45% | 59.95% |
| Hybrid best mean | clusters30_top3_k3_inverse_distance_geographic_medoid | 60.4 | 146.9 | 32.75% | 46.45% | 59.85% |

## Area classifier diagnostics

| Areas | Train top-1 | Validation top-1 | Validation top-3 recall | Training class sizes |
|---|---:|---:|---:|---|
| 30 | 100.00% | 43.75% | 69.80% | 80–323 |
| 60 | 100.00% | 38.55% | 62.60% | 24–199 |

The area classifier fits training perfectly but generalizes much less strongly; its scores are not calibrated confidence estimates. True-area recall is based on artificial nearest-center labels and is not identical to coordinate accuracy, especially near boundaries. Top-three gates outperform single-area gates in this grid, consistent with the risk of excluding plausible areas too early.

![Gate comparison](gate_comparison.png)

![Validation error maps](error_maps.png)

## All candidates

| Areas | Top areas | k | Aggregation | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---|---:|---:|---:|---:|
| 30 | 1 | 1 | uniform_projected_mean | 86.4 | 171.3 | 28.15% | 52.80% |
| 30 | 1 | 1 | inverse_distance_projected_mean | 86.4 | 171.3 | 28.15% | 52.80% |
| 30 | 1 | 1 | inverse_distance_geographic_medoid | 86.4 | 171.3 | 28.15% | 52.80% |
| 30 | 1 | 3 | uniform_projected_mean | 80.1 | 170.6 | 24.85% | 54.55% |
| 30 | 1 | 3 | inverse_distance_projected_mean | 79.4 | 170.3 | 25.35% | 54.50% |
| 30 | 1 | 3 | inverse_distance_geographic_medoid | 83.9 | 171.0 | 27.70% | 53.60% |
| 30 | 1 | 5 | uniform_projected_mean | 81.3 | 170.8 | 23.75% | 54.20% |
| 30 | 1 | 5 | inverse_distance_projected_mean | 80.7 | 170.4 | 24.55% | 54.20% |
| 30 | 1 | 5 | inverse_distance_geographic_medoid | 84.1 | 170.3 | 27.55% | 53.30% |
| 30 | 1 | 10 | uniform_projected_mean | 80.2 | 171.8 | 21.70% | 54.15% |
| 30 | 1 | 10 | inverse_distance_projected_mean | 80.0 | 171.3 | 22.55% | 54.25% |
| 30 | 1 | 10 | inverse_distance_geographic_medoid | 82.3 | 170.0 | 26.50% | 54.30% |
| 30 | 1 | 20 | uniform_projected_mean | 81.6 | 173.1 | 19.00% | 54.00% |
| 30 | 1 | 20 | inverse_distance_projected_mean | 80.7 | 172.5 | 19.70% | 54.10% |
| 30 | 1 | 20 | inverse_distance_geographic_medoid | 84.4 | 171.6 | 24.75% | 54.25% |
| 30 | 3 | 1 | uniform_projected_mean | 66.2 | 156.0 | 33.45% | 58.00% |
| 30 | 3 | 1 | inverse_distance_projected_mean | 66.2 | 156.0 | 33.45% | 58.00% |
| 30 | 3 | 1 | inverse_distance_geographic_medoid | 66.2 | 156.0 | 33.45% | 58.00% |
| 30 | 3 | 3 | uniform_projected_mean | 93.8 | 149.8 | 22.30% | 51.95% |
| 30 | 3 | 3 | inverse_distance_projected_mean | 91.4 | 148.8 | 22.95% | 52.75% |
| 30 | 3 | 3 | inverse_distance_geographic_medoid | 60.4 | 146.9 | 32.75% | 59.85% |
| 30 | 3 | 5 | uniform_projected_mean | 99.1 | 151.6 | 17.70% | 50.15% |
| 30 | 3 | 5 | inverse_distance_projected_mean | 97.0 | 150.3 | 18.30% | 50.75% |
| 30 | 3 | 5 | inverse_distance_geographic_medoid | 63.2 | 148.7 | 31.25% | 58.70% |
| 30 | 3 | 10 | uniform_projected_mean | 106.6 | 155.3 | 12.45% | 48.05% |
| 30 | 3 | 10 | inverse_distance_projected_mean | 103.7 | 153.5 | 13.55% | 48.75% |
| 30 | 3 | 10 | inverse_distance_geographic_medoid | 67.1 | 148.4 | 28.80% | 58.75% |
| 30 | 3 | 20 | uniform_projected_mean | 116.2 | 161.5 | 9.10% | 44.05% |
| 30 | 3 | 20 | inverse_distance_projected_mean | 113.5 | 159.4 | 9.90% | 45.55% |
| 30 | 3 | 20 | inverse_distance_geographic_medoid | 71.4 | 148.2 | 25.85% | 57.95% |
| 60 | 1 | 1 | uniform_projected_mean | 71.1 | 165.1 | 29.50% | 56.00% |
| 60 | 1 | 1 | inverse_distance_projected_mean | 71.1 | 165.1 | 29.50% | 56.00% |
| 60 | 1 | 1 | inverse_distance_geographic_medoid | 71.1 | 165.1 | 29.50% | 56.00% |
| 60 | 1 | 3 | uniform_projected_mean | 70.5 | 164.4 | 28.80% | 56.65% |
| 60 | 1 | 3 | inverse_distance_projected_mean | 70.1 | 164.3 | 29.35% | 56.55% |
| 60 | 1 | 3 | inverse_distance_geographic_medoid | 71.0 | 164.9 | 29.95% | 55.90% |
| 60 | 1 | 5 | uniform_projected_mean | 71.0 | 164.6 | 29.25% | 56.40% |
| 60 | 1 | 5 | inverse_distance_projected_mean | 70.3 | 164.3 | 29.70% | 56.45% |
| 60 | 1 | 5 | inverse_distance_geographic_medoid | 71.0 | 164.5 | 29.80% | 56.15% |
| 60 | 1 | 10 | uniform_projected_mean | 70.4 | 165.4 | 27.25% | 56.85% |
| 60 | 1 | 10 | inverse_distance_projected_mean | 70.0 | 165.0 | 28.05% | 56.70% |
| 60 | 1 | 10 | inverse_distance_geographic_medoid | 71.0 | 164.7 | 29.35% | 56.55% |
| 60 | 1 | 20 | uniform_projected_mean | 72.0 | 166.4 | 24.85% | 56.55% |
| 60 | 1 | 20 | inverse_distance_projected_mean | 71.3 | 165.9 | 26.05% | 56.70% |
| 60 | 1 | 20 | inverse_distance_geographic_medoid | 72.8 | 165.5 | 28.15% | 56.60% |
| 60 | 3 | 1 | uniform_projected_mean | 59.9 | 154.5 | 33.65% | 58.95% |
| 60 | 3 | 1 | inverse_distance_projected_mean | 59.9 | 154.5 | 33.65% | 58.95% |
| 60 | 3 | 1 | inverse_distance_geographic_medoid | 59.9 | 154.5 | 33.65% | 58.95% |
| 60 | 3 | 3 | uniform_projected_mean | 89.1 | 149.7 | 23.55% | 52.85% |
| 60 | 3 | 3 | inverse_distance_projected_mean | 88.2 | 148.7 | 24.30% | 53.45% |
| 60 | 3 | 3 | inverse_distance_geographic_medoid | 59.3 | 149.4 | 33.30% | 60.15% |
| 60 | 3 | 5 | uniform_projected_mean | 94.5 | 149.8 | 19.65% | 51.80% |
| 60 | 3 | 5 | inverse_distance_projected_mean | 91.8 | 148.4 | 20.05% | 52.35% |
| 60 | 3 | 5 | inverse_distance_geographic_medoid | 58.9 | 147.7 | 32.15% | 59.95% |
| 60 | 3 | 10 | uniform_projected_mean | 104.9 | 153.7 | 14.95% | 48.55% |
| 60 | 3 | 10 | inverse_distance_projected_mean | 102.2 | 151.8 | 15.50% | 49.30% |
| 60 | 3 | 10 | inverse_distance_geographic_medoid | 59.9 | 148.6 | 30.30% | 60.00% |
| 60 | 3 | 20 | uniform_projected_mean | 113.4 | 157.9 | 11.35% | 45.95% |
| 60 | 3 | 20 | inverse_distance_projected_mean | 110.0 | 155.7 | 12.40% | 47.00% |
| 60 | 3 | 20 | inverse_distance_geographic_medoid | 63.7 | 150.8 | 27.20% | 59.65% |

Fit, selection, evaluation and artifact export took 2.22 seconds. This is not a controlled inference benchmark.

## Interpretation and limits

The median-selected hybrid reduces median error about 34.5% relative to median-selected unrestricted retrieval. The mean-selected hybrid reduces mean error about 10.3% relative to mean-selected unrestricted retrieval. Selected 30-area/top-3/k=3 and 60-area/top-3/k=5 medoids have similar validation scores; a 1.5 km median difference alone is not strong evidence that one generalizes better.

Sixty hybrid candidates share one repeatedly used development validation set. Selection optimism is possible; no independent test evaluation or confidence intervals are provided. This supports the tested hybrid on this split, not every possible area-classifier design. StreetCLIP's unknown pretraining overlap remains an additional limitation.

## Artifacts and reproduction

- `config.json`, `metrics.json`: declared choices, every candidate and classification/gate diagnostics.
- `candidate_predictions.npz`: all 60 × 2,000 predictions, errors, medoid row references, names and validation indices.
- `selected_by_median_predictions.csv`, `best_by_mean_predictions.csv`: readable selected outputs.
- `verification.json`: split, training-only fits, gate-membership and metric checks.
- `../../data/models/hybrid_geolocation_v1.joblib`: both k-means/classifier models, training cluster labels, retained indices and selected configurations.
- `../../data/embeddings/hybrid_geolocation_v1_neighbors.npz`: saved gate probabilities and retrieved references/distances. Diagnostic validation labels are clearly separate.

```sh
project/.venv/bin/python project/scripts/hybrid_geolocation.py
project/.venv/bin/python project/scripts/report_hybrid_geolocation.py
```

Completed runs are protected against overwrite. Notebook Run All remains read-only. Proposed next step: choose and lock a candidate/protocol, then evaluate on the untouched official test selection before further tuning. A small demo can use the same selected inference pipeline.
