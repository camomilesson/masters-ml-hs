# Reserved-holdout comparison — fixed three-model evaluation

Compare original6,396-reference hard gate, expanded26,396-reference hard gate and expanded26,396-reference soft ranking at λ=0.005. All use60 training-only geographic clusters and a five-neighbour geographic medoid weighted by original inverse cosine distance. Classifiers/references/settings are unchanged; no refit or selection from these scores.

The manifest and model hashes plus paired-bootstrap analysis were locked before holdout inference. All three pipelines reproduced their prior2,000-image validation predictions before any holdout predictions. Each method sees exactly the same1,000 images from unique, unseen capture sequences. The minimum training–holdout gap is1.000km (expanded references); no shared training IDs or sequences. All JPEGs passed size/CRC checks. Official test is not rescored.

| Fixed approach | Median km | Mean km | P90 km | Within25km | Within50km | Within100km |
|---|---:|---:|---:|---:|---:|---:|
| Original hard gate (6,396) | 52.1 | 152.1 | 480.0 | 35.0% | 49.3% | 61.0% |
| Expanded hard gate (26,396) | 27.8 | 115.4 | 393.2 | 47.9% | 60.1% | 71.4% |
| Expanded soft λ=0.005 (26,396) | 21.2 | 103.7 | 384.5 | 53.5% | 64.0% | 74.7% |

## Paired improvements and uncertainty

Approximate95% percentile intervals from2,000 paired sequence-bootstrap draws; since every sequence has one image, this equals paired image resampling. These intervals do not capture all spatial/photographer dependence. Negative error differences favour the first model.

| Comparison | Median difference km [95% interval] | Mean difference km [95% interval] |
|---|---:|---:|
| expanded soft minus expanded hard | -6.7 [-9.9, -3.5] | -11.7 [-19.5, -3.2] |
| expanded hard minus original hard | -24.3 [-31.7, -18.5] | -36.7 [-48.3, -25.3] |

Soft minus expanded hard: median difference-6.7km; mean difference-11.7km. Expanded hard minus original: median difference-24.3km; mean difference-36.7km. These are paired comparisons on this selected holdout, not changes measured against development scores.


## Development versus fresh holdout

| Model | Development median / mean km | Holdout median / mean km |
|---|---:|---:|
| Original hard gate (6,396) | 58.9 / 147.7 | 52.1 / 152.1 |
| Expanded hard gate (26,396) | 44.1 / 135.6 | 27.8 / 115.4 |
| Expanded soft λ=0.005 (26,396) | 37.4 / 124.1 | 21.2 / 103.7 |

![Holdout error distributions](error_cdf.png)

![Holdout spatial errors](error_maps.png)

## Interpretation limits

This holdout was reserved from unused official-training sequences, not a new independent collection or the official test. Selection required new sequences and a1km gap from every existing pilot image, which restricts the available geography. Catalonia contributes235 images, Murcia2 and Castilla-La Mancha4. Absolute scores therefore describe this selected sample; do not treat them as population-representative Spain accuracy or make reliable region-level claims from tiny groups. The paired comparisons are more informative than directly comparing absolute scores across validation/official-test/this holdout. Geographic labels entered scoring only, after fixed predictions.

The earlier official-test99.7/169.0km result belongs to the original6,396-reference model. It must not be relabelled as performance of the expanded or soft model. External StreetCLIP pretraining overlap remains unknown. Seeing these holdout scores makes this set exposed for subsequent development; no further tuning was done from these outcomes.

All recorded model hashes stay unchanged. Independent verification checks all3,000 predictions, recomputed metrics, intervals, sampled bootstrap draws and great-circle distances. The original official-test model and feature cache hashes are also unchanged. Notebook Run All remains read-only.

Artifacts: protocol.json, holdout_manifest.csv, geometry_audit.json, extraction.json, development_reproduction.json, metrics.json, predictions.csv/npz, verification.json, plots; holdout features/IDs under data/embeddings/holdout_v1_streetclip*. Scripts: lock_holdout_v1.py, extract_holdout_v1.py, evaluate_holdout_v1.py, report_holdout_v1.py. Completed protocols/features/scores are protected from accidental overwrite.
