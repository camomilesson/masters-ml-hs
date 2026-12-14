# Initial coordinate baselines — frozen split v1

Measured 11 December 2026. Development-validation results, with no official-test evaluation and no hyperparameter tuning.

## Protocol

Use the existing 10,000-image mainland Spain pilot and cached ImageNet ResNet18 embeddings (512 features). The user adopted the measured split before model fitting: 6,396 retained training, 2,000 validation, 1,604 excluded by a 1 km buffer. Individual validation photos are sampled proportionally across autonomous communities. No whole areas are held out.

Canonical assignments and hashes: `../../audit/split_v1.csv` and `split_v1.json`. The original trial files remain historical evidence. Excluded rows never enter fitting or retrieval.

## Models

- **Constant:** arithmetic mean of projected training coordinates. This is a squared-error constant baseline, not a geographical geometric median.
- **Nearest neighbor:** one retained-training image by cosine distance in raw frozen CNN features; predict its recorded coordinates.
- **Ridge:** training-only StandardScaler followed by two-output Ridge, alpha=1, intercept enabled, Cholesky solver. No PCA or validation fitting.

Coordinates are projected from WGS84 to azimuthal equidistant centered at 40°N, 3°W, represented as east/north kilometers. Predictions are inverse-transformed before evaluation. Projected pairwise distances are approximate; geographic metrics use spherical haversine with mean Earth radius 6,371.0088 km. Outputs are not clipped or snapped to Spain.

## Results

| Model | Median km | Mean km | 90th percentile km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
| Constant training mean | 314.8 | 316.3 | 485.0 | 0.15% | 1.95% | 5.45% |
| 1-NN, cosine ResNet18 | 305.2 | 328.2 | 700.6 | 15.10% | 20.10% | 27.30% |
| Ridge, standardized ResNet18 | 281.7 | 297.5 | 502.4 | 0.35% | 1.75% | 7.95% |

Ridge reduces median error by about 10.5% and mean error by 5.9% relative to the constant predictor, but rarely produces close predictions. Retrieval has many more close matches, yet its severe misses make mean error worse than the constant. These first baselines are not reliable localizers.

![Validation error maps](error_maps.png)

![Error cumulative distribution](error_cdf.png)

The constant benefits centrally located regions; regional scores and counts are included in `metrics.json` and the main notebook. Regional subsets can be small (25 images for La Rioja and Murcia). All estimates come from one development split; no confidence intervals or multiple-split robustness runs have been performed. There is still potential visual/creator correlation despite the buffer.

A GPS-only reference diagnostic gives a median distance of 2.03 km to the nearest retained training photo. This is not a usable predictor; it indicates nearby references often exist even when image-based retrieval selects a distant one.

## Runtime

Wall times on the local Mac, with BLAS threads limited to six. Fit excludes artifact loading and projection; prediction includes inverse projection for regressors. Encoding and geographic-metric computation are excluded. Single-run subsecond times are indicative, not a controlled inference benchmark.

| Model | Fit seconds | Predict 2,000 seconds |
|---|---:|---:|
| Constant training mean | 0.00009 | 0.00044 |
| 1-NN, cosine ResNet18 | 0.00778 | 0.09189 |
| Ridge, standardized ResNet18 | 0.02976 | 0.00273 |

## Retrieval examples

![Smallest, median-ranked and largest-error retrieval pairs](retrieval_examples.png)

Examples were selected deterministically by rank, not manually curated. Queries and training-reference IDs are recorded in `metrics.json`. Photos originate from [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m) (dataset marked CC BY-SA 4.0); original creator/provenance metadata is retained in local `data/metadata/train_mainland.csv`.

## Artifacts and checks

- `metrics.json`: exact scores, model configurations, environment versions, hashes, timings, regional results and example IDs.
- `validation_predictions.csv`: all 6,000 predictions, true/predicted coordinates, geographic errors and retrieval IDs.
- `verification.json`: successful artifact integrity, split-isolation, independent-distance and serialized-predictor checks.
- `../../data/models/baselines_v1.joblib`: fitted models, retained reference row indices and projection.

Verification confirms identical validation IDs across models; the retrieval reference index uses retained training only; scaler means match retained training features; scores recompute from saved errors; sampled geographic errors match sklearn's independent haversine calculation; serialized regressors reproduce saved predictions.

## Reproduce from workspace root

```sh
project/.venv/bin/python project/scripts/freeze_split.py
project/.venv/bin/python project/scripts/run_baselines.py
project/.venv/bin/python project/scripts/verify_baselines.py
```

The freezer verifies existing assignments and refuses a different overwrite. The baseline runner reuses cached features and does not download data or load the official test set. Re-running replaces these baseline results; record separate directories for future tuned experiments so these initial results remain comparable.

Proposed next work: predeclare a small ridge-alpha sweep and retrieval variants, then compare them on this same split. More complex models and larger datasets should follow what those comparisons reveal.

Sources: [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [NearestNeighbors](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestNeighbors.html), [PROJ AEQD](https://proj.org/en/stable/operations/projections/aeqd.html).
