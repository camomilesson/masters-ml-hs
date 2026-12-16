# Final frozen-model official-test evaluation

Frozen `full_expansion_v1`: **44.7 km median**, **116.8 km mean**, on all **1,816** existing mainland official-test photos; 58,491 training references.

## Same-query comparison

| Metric | Original hard gate | Final soft model |
|---|---:|---:|
| Median error (km) | 99.67 | 44.73 |
| Mean error (km) | 168.98 | 116.81 |
| P90 error (km) | 440.63 | 333.55 |
| Within 25 km | 20.76% | 36.23% |
| Within 50 km | 35.24% | 52.59% |
| Within 100 km | 50.06% | 66.13% |

Paired median change (final − original): **-54.9 km**, approximate sequence-group bootstrap 95% interval **[-68.7, -43.5] km**; 1,000 resamples. This comparison combines increased reference coverage and model changes; it does not isolate a single component.

![Test comparison](test_comparison.png)

## Protocol and checks

- No fitting, tuning or photo filtering by outcome. The deployed predictor code was used with checksum-verified cached features from the same pinned encoder.
- All 2,000 saved development predictions reproduced before test scoring. All 1,816 test errors independently recomputed.
- No shared training/test IDs or capture sequences; minimum training gap exceeds 1 km. Model hash unchanged. Original test results preserved.
- Coordinates are used only for scoring and separation checks, never as query inputs.
- Timing covers cached-feature classification/retrieval/medoid, excluding encoding.

## Interpretation and limitations

- Official test previously scored for original hard-gate model; selected test photos used in live demos. Not a pristine untouched test. No test-driven fitting or tuning in this evaluation.
- Uneven regional coverage; sequence bootstrap does not cover all spatial dependence.
- External StreetCLIP pretraining overlap remains unknown.
- Reference coverage changes along with model formulation versus original model; not a controlled single-component ablation.

## Reproduce

```sh
project/.venv/bin/python project/scripts/evaluate_full_model_test.py
project/.venv/bin/python project/scripts/report_full_model_test.py
```

The evaluator refuses to overwrite completed results. The reporting command is read-only with respect to the model and saved predictions. `protocol.json` was written before scoring; `metrics.json`, `predictions.csv`, and `verification.json` retain results and checksums.
