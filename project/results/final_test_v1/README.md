# Locked official-test evaluation

## What was locked

Before official-test prediction/scoring, freeze the development-median-selected hybrid: **60 training-only geographic clusters → top-three predicted areas → five-neighbor inverse-distance geographic medoid**. Keep the existing fitted classifier/clusters and **6,396 retained training references**, without adding validation/excluded images or retraining. The two fixed references (unrestricted StreetCLIP 1-NN and k=10 weighted medoid) were also declared before scoring. Their test outcomes do not choose a different final model.

`protocol.json` records the lock, model hash, fixed references, metrics and official-test selection. `analysis_plan.json` records the capture-sequence bootstrap before scoring. The pre-existing mainland filter yields **1,816 official-test images**; no score-dependent filtering. Dataset held-out evaluation does not exclude unknown overlap with StreetCLIP's unreleased pretraining data.

## Separation and preparation

- Shared fitted-training/test image IDs: 0; shared sequences: 0.
- Every test image is at least 1 km from fitted training; minimum 1.002363 km, median 3.74 km. This checks the selected references, not every global dataset image.
- Download: 1,813 new images, 3 cached, 37.5 seconds, zero failures/retries; CRC and size verified.
- Frozen pinned StreetCLIP extraction: 140.3 seconds on MPS; 1,816 × 768 float32, 5.58 MB. No test fitting or preprocessing adaptation.
- Locked inference first reproduces all 2,000 prior validation predictions for the hybrid and both references.

## Official-test scores

| Fixed method | Median km | Mean km | 90th percentile km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
| Locked hybrid: 60 areas / top 3 / k=5 | 99.7 | 169.0 | 440.6 | 20.76% | 35.24% | 50.06% |
| Fixed reference: unrestricted 1-NN | 150.3 | 219.9 | 530.1 | 19.93% | 30.01% | 40.25% |
| Fixed reference: unrestricted k=10 medoid | 149.2 | 197.5 | 439.1 | 13.99% | 24.12% | 37.33% |

The locked hybrid's development-validation median/mean was **58.9/147.7 km**, versus test **99.7/169.0 km**. Validation gains do not transfer in full. All three methods have worse test than development scores, so this is not uniquely a hybrid effect. Differences in sample distribution/reference coverage and validation selection optimism are plausible contributors; these data do not isolate their causes. Nearest-reference median distance is 3.74 km on test versus 2.03 km on validation.

## Approximate uncertainty

The test images contain **1141 capture sequences**. Use 1,000 percentile-bootstrap resamples of complete sequence groups (seed20261211), with the same resample for every fixed method. These approximate intervals account for within-sequence dependence, not all spatial/creator correlation or dataset-selection effects. They are not a guarantee of performance on a new population.

| Locked hybrid metric | Point estimate | Approximate 95% interval |
|---|---:|---:|
| Median km | 99.67 km | 86.76–114.48 km |
| Mean km | 168.98 km | 158.83–180.01 km |
| Within 25 km | 20.76% | 18.64–22.88% |
| Within 100 km | 50.06% | 47.14–52.94% |

Paired hybrid-minus-reference bootstrap intervals are in `metrics.json`; do not reinterpret multiple metrics as independently confirmed discoveries.

![Official-test error maps](test_error_maps.png)

![Official-test error distribution](test_error_cdf.png)

## Limits and next steps

This is the locked fitted pipeline, not a model refitted on all available official-training data. The operational mainland filter is based on labels and bounds rather than a precise coastline polygon. Test sequences repeat, and geographic coverage is uneven. StreetCLIP pretraining overlap remains unknown. Official-test scores were not used to select a different configuration. Further model changes would need new independent evaluation, rather than treating this test as still unseen.

Next: build a small demo and prepare the course report around these measured results, validation-to-test gap and limitations. Preserve the locked package as the reported reference.

## Artifacts

- `protocol.json`, `analysis_plan.json`: time-stamped pre-scoring model/evaluation decisions.
- `test_manifest.csv`, `geometry_audit.json`, `test_geometry.csv`: fixed official-test selection and separation.
- `download.json`, `extraction.json`: preparation measurements and hashes.
- `development_reproduction.json`: prior validation outputs match the locked predictor before test scoring.
- `predictions.csv`, `metrics.json`, `verification.json`: all three methods, per-image errors, regional results, intervals and integrity checks.
- `../../data/models/final_geolocation_v1.joblib`: selected classifier/clusters, fixed training feature/GPS reference set, settings and provenance.
- `../../data/embeddings/test_streetclip.npy`, `test_streetclip_ids.csv`: cached features and aligned test labels/IDs.

## Reproduction

```sh
project/.venv/bin/python project/scripts/lock_final_protocol.py
project/.venv/bin/python project/scripts/audit_final_test_geometry.py
project/.venv/bin/python project/scripts/download_official_test.py
project/.venv/bin/python project/scripts/extract_official_test.py
project/.venv/bin/python project/scripts/evaluate_final_test.py
project/.venv/bin/python project/scripts/report_final_test.py
```

Completed extraction/scoring are protected against overwrite; existing locked protocol is preserved. The report script reads saved results and regenerates diagnostics without scoring new candidates. Notebook Run All is read-only.
