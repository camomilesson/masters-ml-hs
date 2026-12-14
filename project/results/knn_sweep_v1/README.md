# Nearest-neighbor k and aggregation sweep

Same original frozen ResNet18 embeddings, retained training reference set (6,396), and 2,000 frozen validation photos. No new encoder, images or official-test evaluation.

Predeclared k values: 1, 3, 5, 10, 20. Compare uniform coordinate averaging, inverse-cosine-distance weighted averaging (both in AEQD kilometers), and a weighted geographic medoid: an actual retrieved point minimizing weighted geographic distances to its peers. Medoid ties choose the earliest retrieved point. Zero-distance matches receive exclusive weight when present.

Primary selection remains validation median error, consistent with earlier experiments. Best mean-error configuration is also shown because these objectives may favor different candidates. Scores are validation-tuned estimates; comparing 15 rows (three identical k=1 controls) does not constitute independent test evaluation.

| k | Aggregation | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---|---:|---:|---:|---:|---:|
| 1 | Uniform coordinate mean | 305.2 | 328.2 | 15.10% | 20.10% | 27.30% |
| 1 | Distance-weighted mean | 305.2 | 328.2 | 15.10% | 20.10% | 27.30% |
| 1 | Distance-weighted medoid | 305.2 | 328.2 | 15.10% | 20.10% | 27.30% |
| 3 | Uniform coordinate mean | 270.8 | 287.7 | 5.60% | 9.60% | 18.60% |
| 3 | Distance-weighted mean | 267.8 | 286.6 | 5.75% | 9.85% | 18.80% |
| 3 | Distance-weighted medoid | 285.4 | 304.0 | 14.10% | 19.10% | 27.10% |
| 5 | Uniform coordinate mean | 264.2 | 280.2 | 3.30% | 7.35% | 16.50% |
| 5 | Distance-weighted mean | 263.6 | 279.0 | 3.55% | 7.35% | 16.95% |
| 5 | Distance-weighted medoid | 276.4 | 287.4 | 13.50% | 19.35% | 27.95% |
| 10 | Uniform coordinate mean | 262.3 | 279.3 | 1.35% | 4.55% | 13.50% |
| 10 | Distance-weighted mean | 260.6 | 277.9 | 1.60% | 4.80% | 13.75% |
| 10 | Distance-weighted medoid | 267.3 | 279.6 | 11.50% | 17.15% | 26.05% |
| 20 | Uniform coordinate mean | 273.3 | 283.4 | 1.25% | 3.20% | 10.40% |
| 20 | Distance-weighted mean | 273.5 | 281.9 | 1.40% | 3.55% | 10.90% |
| 20 | Distance-weighted medoid | 271.8 | 276.6 | 9.00% | 14.55% | 23.30% |

Selected by median: **k10_inverse_distance_projected_mean**, median 260.6 km / mean 277.9 km. Best by mean: **k20_inverse_distance_geographic_medoid**, median 271.8 km / mean 276.6 km.

![Sweep curves](sweep.png)

Averaging may reduce large misses while sacrificing close matches, or move predictions between distinct geographic modes. The medoid always returns a retrieved training point but is not guaranteed to identify the correct geographic group. Judge mean, median and close-match rates together.

Artifacts: `config.json`, `metrics.json`, `validation_predictions.csv` (all 30,000 predictions), `verification.json`. The index/selection is saved in `../../data/models/knn_sweep_v1.joblib`; retrieved row IDs/distances in `../../data/embeddings/knn_sweep_v1_neighbors.npz`. Original baseline and neural experiment artifacts are preserved.

Run explicitly from the workspace root: `project/.venv/bin/python project/scripts/knn_sweep.py`. Completed result directories are protected against overwrite. Notebook Run All remains read-only.
