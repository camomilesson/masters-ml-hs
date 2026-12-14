# StreetCLIP: representation and coordinate-model comparison

Pinned model: `geolocal/StreetCLIP`, revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`. Vision transformer with projected 768-dimensional image features, evaluated in float32 on MPS. Text-model weights from the shared checkpoint are unused. Use the pinned official image processor: RGB, bicubic resize to 336, center crop 336, CLIP normalization. Store unnormalized projected features; cosine retrieval normalizes implicitly, ridge uses train-only StandardScaler.

## Extraction benchmark and full cache

| Batch | Benchmark images | Seconds | Images/sec |
|---|---:|---:|---:|
| 4 | 64 | 5.13 | 12.47 |
| 8 | 64 | 5.02 | 12.76 |
| 16 | 64 | 4.98 | 12.85 |

Batch 16 selected by throughput. Benchmark feature max absolute difference across tested batch sizes: 0.00000858. Full extraction: **826.2 seconds** / **12.10 images/sec** for 10,000 images. Cache: 10,000 × 768 float32, 30.72 MB. Timing includes decoding/preprocessing, inference, CPU copy and synchronization; model loading and warmup are excluded. Incremental cache writes/flushes are included in full-run time.

## Evaluation protocol

Same 6,396 retained training and 2,000 validation images, unchanged split v1 and 1 km buffer. All excluded images stay out of fitting/retrieval, though their frozen embeddings are cached for future reuse. Official test data is never loaded. Only the image representation package changes: architecture, model size, resolution and pretraining differ, so this is not an architecture-only comparison.

Repeat the same ridge alphas (0.01 through 100,000, eight candidates) and kNN k=1/3/5/10/20 with uniform coordinate mean, inverse-distance coordinate mean and inverse-distance geographic medoid. All coordinate means/regression use the same AEQD kilometers and inverse conversion. Primary selection remains validation median error; also summarize best kNN mean. These are development-validation-selected estimates after multiple experiments, not final test results.

## Matched prediction settings

| Settings | Encoder | Median km | Mean km | Within 25 km | Within 100 km |
|---|---|---:|---:|---:|---:|
| 1-NN | ResNet18 | 305.2 | 328.2 | 15.10% | 27.30% |
| 1-NN | StreetCLIP | 89.9 | 195.3 | 31.65% | 51.50% |
| k=10 weighted mean | ResNet18 | 260.6 | 277.9 | 1.60% | 13.75% |
| k=10 weighted mean | StreetCLIP | 160.1 | 185.4 | 7.45% | 31.80% |
| k=20 weighted medoid | ResNet18 | 271.8 | 276.6 | 9.00% | 23.30% |
| k=20 weighted medoid | StreetCLIP | 113.0 | 169.4 | 20.25% | 46.60% |
| Ridge alpha=1,000 | ResNet18 | 277.4 | 291.0 | 0.55% | 8.05% |
| Ridge alpha=1,000 | StreetCLIP | 187.0 | 208.6 | 1.15% | 19.25% |

![Matched encoder comparison](encoder_comparison.png)

## Selected configurations

| Model selection | Configuration | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---|---:|---:|---:|---:|---:|
| Ridge by median | alpha=100.0 | 183.6 | 209.1 | 1.30% | 4.75% | 18.15% |
| kNN by median | k1_uniform_projected_mean | 89.9 | 195.3 | 31.65% | 41.80% | 51.50% |
| kNN best mean | k10_inverse_distance_geographic_medoid | 101.6 | 163.6 | 25.30% | 36.20% | 49.75% |

## All kNN candidates

| k | Aggregation | Median km | Mean km | Within 25 km | Within 100 km |
|---|---|---:|---:|---:|---:|
| 1 | Uniform coordinate mean | 89.9 | 195.3 | 31.65% | 51.50% |
| 1 | Distance-weighted mean | 89.9 | 195.3 | 31.65% | 51.50% |
| 1 | Distance-weighted medoid | 89.9 | 195.3 | 31.65% | 51.50% |
| 3 | Uniform coordinate mean | 140.9 | 181.9 | 15.70% | 39.65% |
| 3 | Distance-weighted mean | 137.9 | 180.1 | 16.25% | 40.00% |
| 3 | Distance-weighted medoid | 91.1 | 175.2 | 30.65% | 52.00% |
| 5 | Uniform coordinate mean | 144.4 | 182.4 | 10.85% | 35.40% |
| 5 | Distance-weighted mean | 143.1 | 180.3 | 11.00% | 36.10% |
| 5 | Distance-weighted medoid | 91.9 | 169.1 | 28.85% | 51.55% |
| 10 | Uniform coordinate mean | 161.7 | 188.0 | 7.00% | 31.10% |
| 10 | Distance-weighted mean | 160.1 | 185.4 | 7.45% | 31.80% |
| 10 | Distance-weighted medoid | 101.6 | 163.6 | 25.30% | 49.75% |
| 20 | Uniform coordinate mean | 176.1 | 197.8 | 3.60% | 25.30% |
| 20 | Distance-weighted mean | 172.2 | 195.1 | 4.00% | 26.30% |
| 20 | Distance-weighted medoid | 113.0 | 169.4 | 20.25% | 46.60% |

![StreetCLIP k sweep](knn_sweep.png)

![Validation error maps](error_maps.png)

## Ridge grid

| Alpha | Train median km | Validation median km | Validation mean km |
|---|---:|---:|---:|
| 0.01 | 168.1 | 189.6 | 211.7 |
| 0.1 | 168.4 | 188.2 | 211.0 |
| 1.0 | 169.8 | 184.6 | 210.4 |
| 10.0 | 172.1 | 185.8 | 210.5 |
| 100.0 | 173.7 | 183.6 | 209.1 |
| 1000.0 | 180.3 | 187.0 | 208.6 |
| 10000.0 | 200.8 | 203.1 | 219.7 |
| 100000.0 | 239.3 | 241.7 | 248.9 |

## Provenance and limitations

StreetCLIP was pretrained on an unreleased set of geotagged street imagery. Pretraining overlap with our photographs cannot be independently ruled out. Treat it as an external pretrained reference, not a clean proof of generalization to images absent from all prior training. The model card lists CC BY-NC 4.0. No encoder fine-tuning, text prompting or external location API is used here.

One development split is reused for selection; no multiple-seed confidence estimates or official-test evaluation. Best k values are best within the declared grid, not global optima.

## Artifacts and reproduction

- `model_provenance.json`, `extraction_config.json`, `extraction_benchmark.json`, `extraction.json`: pinned weights, preprocessing, measured extraction cost and cache checksum.
- `evaluation_config.json`, `metrics.json`: exact grids, every score and selected models.
- `knn_validation_predictions.csv`, `ridge/predictions.csv`: aligned predictions with coordinate errors; `verification.json`: completed integrity checks.
- `../../data/embeddings/pilot_streetclip.npy`, `pilot_streetclip_ids.csv`: complete features and label/ID alignment.
- `../../data/models/streetclip_{knn,ridge}_v1.joblib`: selected model artifacts; original ResNet18 caches/models remain preserved.

```sh
project/.venv/bin/python project/scripts/extract_streetclip.py --mode benchmark
project/.venv/bin/python project/scripts/extract_streetclip.py --mode extract
project/.venv/bin/python project/scripts/evaluate_streetclip.py
project/.venv/bin/python project/scripts/report_streetclip.py
```

Extraction resumes from its progress file if incomplete; completed caches and evaluation runs are protected against overwrite. Notebook Run All remains read-only. Source: [StreetCLIP model card](https://huggingface.co/geolocal/StreetCLIP).
