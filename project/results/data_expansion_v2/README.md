# Data expansion v2 — development results

The official-test model and its scores are preserved. This follow-up compares nested training sets on the original development validation only. A fresh 1,000-image holdout was frozen before downloads; it remains unscored.

## Retrieval diagnostics motivating the experiment

On validation, a reference within25km exists among the unrestricted top20 visual matches for73.05% of queries, versus31.65% for top1. The top-three-area gate removes every reference within25km for29.41% of queries that have one. These use true query locations to inspect candidates; they are oracle diagnostics, not achievable prediction scores. Nearby geographic reference coverage is already strong (median2.03km), so more data is a learning experiment, not evidence that geographic sparsity is the main problem.

## Sampling and evaluation

20,000 additional training images, selected by0.25-degree spatial round robin, expand the10,000-image original development corpus to30,000. The original6,396 retained training references grow to16,396 and26,396. Original2,000 validation and1,604 excluded pilot rows stay out of training. Fresh holdout:1,000 new capture sequences, >=1km from every original pilot image; all their sequences excluded from training. Every training reference is >=1km from both validation and fresh holdout.

There are only19,556 mainland source sequences. The expansion permits up to4 training images per sequence and prefers new sequences; a cap of3 could supply only19,200 of the20,000 additions after exclusion/buffering. Thus the comparison changes both image count and within-sequence sampling; validation and holdout remain sequence-disjoint from training.

Keep the pinned StreetCLIP encoder/preprocessing unchanged. Refit train-only KMeans60 and StandardScaler+LogisticRegression C1 at each expanded size, then use top3 areas/k5 inverse-distance geographic medoid. Original-size model is reused and its median reproduced exactly. Also compare fixed unrestricted1NN and k10medoid. No new hyperparameter sweep.

| Training images | Method | Median km | Mean km | Within25km | Within100km |
|---:|---|---:|---:|---:|---:|
| 6,396 | hybrid | 58.9 | 147.7 | 32.1% | 60.0% |
| 6,396 | streetclip_1nn | 89.9 | 195.3 | 31.6% | 51.5% |
| 6,396 | streetclip_k10_medoid | 101.6 | 163.6 | 25.3% | 49.8% |
| 16,396 | hybrid | 49.2 | 140.0 | 36.4% | 63.4% |
| 16,396 | streetclip_1nn | 64.7 | 175.6 | 35.6% | 56.0% |
| 16,396 | streetclip_k10_medoid | 70.9 | 152.0 | 33.2% | 56.1% |
| 26,396 | hybrid | 44.1 | 135.6 | 39.6% | 64.2% |
| 26,396 | streetclip_1nn | 56.3 | 167.6 | 37.5% | 58.7% |
| 26,396 | streetclip_k10_medoid | 59.9 | 147.4 | 35.1% | 58.9% |

![Learning curve](learning_curve.png)

The fixed hybrid median changes from58.9 to44.1km; mean changes from147.7 to135.6km. These remain development results, not a new independent test result.

Download: 526.1s, 917.9MB new JPEGs, no failures. Extract20,000 embeddings: 1624.2s (12.31images/s), float32 shape20,000×768.

## Limits and next step

The middle and largest training sets both cover12,580 distinct sequences; the final10,000 additions add views from existing sequences. Fresh holdout coverage is uneven (Murcia2, Castilla-La Mancha4, Catalonia235 of1,000), reflecting the unused-sequence and distance constraints. It supports a fresh aggregate check for this selected sample, not a population-representative Spain estimate or reliable per-region conclusions. See sampling_audit.json and sampling_map.png.

Fresh holdout remains unscored; use validation to decide whether to test soft geographic weighting or learned feature ranking before a new final check. Do not select based on the already viewed official test. Larger data sets include repeated training sequences, geographic/photographer dependence may persist, and external StreetCLIP pretraining overlap remains unknown. More training rows do not guarantee better retrieval.

Scripts: prepare_expansion_v2.py, download_expansion_v2.py, extract_expansion_v2.py, evaluate_expansion_v2.py, report_expansion_v2.py. Notebook execution reads saved artifacts only.
