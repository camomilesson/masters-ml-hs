# All-eligible mainland expansion — fixed development comparison

| Fixed soft-weighting model | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| 26,396 references | 37.4 | 124.1 | 42.05% | 66.80% |
| 58,491 references | 36.5 | 120.0 | 42.05% | 68.55% |

All 58,491 eligible official-training mainland photos are used. The existing 26,396 references are retained and 32,095 added. All 2,000 development, 1,000 previously reserved holdout and 1,816 official-test IDs and capture sequences are excluded, with >=1 km training separation from each evaluation set. No sequence cap is imposed on training. The 58,491 photos cover 13,103 sequences (previously 12,580); most additions are extra views from existing sequences.

The pinned frozen StreetCLIP encoder and preprocessing are unchanged. Geographic KMeans (60 clusters, n_init=10, seed=20261211) and StandardScaler + LogisticRegression (C=1, max_iter=1000, tol=1e-4) are refitted. Soft lambda=0.005, k=5 and inverse-original-cosine-distance weighted geographic medoid remain fixed. No hyperparameter search.

Only the existing development validation is scored. This set has been reused for earlier model selection; results are development estimates, not independent generalization evidence. Both other evaluations remain unscored by this model. Earlier official-test and reserved-holdout scores belong to their original models. More images also change within-sequence diversity and geographic density, so these factors are not isolated. External pretraining overlap remains unknown.

![Development comparison](development_comparison.png)

Verification reproduced all baseline predictions, independently checked all 2,000 geographic errors and 30 sampled rankings/medoids, and preserved prior model/evaluation hashes. A further 16 raw-image checks reproduced reused and new embeddings within 1e-4 absolute/relative tolerance. See protocol.json, extraction.json, metrics.json, verification.json, encoder_verification.json and regional_metrics.csv.

Resume with `project/.venv/bin/python -u project/scripts/full_expansion_v1.py` from repository root; completed artifacts are reused. The script rechecks downloaded JPEG checksums. Model: `data/models/full_expansion_v1.joblib`; embedding cache: `data/embeddings/full_expansion_v1_streetclip.npy` (both ignored by Git).
