# Soft geographic weighting — development experiment

Keep the expanded 26,396-image training reference, saved 60-area classifier, StreetCLIP embeddings, k=5 and medoid aggregation unchanged. Replace the hard top-three-area exclusion with a finite ranking score for every reference:

`score = cosine_similarity + λ × log(max(P(reference_area | query), 1e-12))`

Select the five highest-scoring references, then take the same geographic medoid weighted by **original cosine distance**. The area score changes ranking only. The probabilities are uncalibrated. λ=0 is unrestricted k=5, which differs from the earlier k=1/k=10 reference baselines.

Predeclare seven λ values: 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2. Select by minimum development median error (first candidate wins ties). No model refit, new images or encoding. Reproduce the hard-gate predictions before comparing.

| Method / λ | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| Hard top-3 gate | 44.1 | 135.6 | 39.6% | 64.2% |
| 0 | 53.7 | 150.8 | 37.0% | 59.8% |
| 0.005 | 37.4 | 124.1 | 42.0% | 66.8% |
| 0.01 | 42.5 | 132.7 | 40.0% | 64.4% |
| 0.02 | 48.4 | 142.9 | 37.4% | 61.8% |
| 0.05 | 55.6 | 149.9 | 36.1% | 60.2% |
| 0.1 | 57.9 | 153.1 | 35.5% | 59.5% |
| 0.2 | 59.5 | 155.1 | 35.0% | 59.1% |

Selected **λ=0.005**, giving **37.4 km median / 124.1 km mean**, versus 44.1/135.6 km with the hard gate. Median improves 15.1%; mean improves 8.5%. Within 25 km rises from 39.6% to 42.0%. Selected candidate neighbours extend outside the old top-three-area gate for 17.3% of validation queries. That is a diagnostic of changed candidates, not a causal attribution of all gains.

![Sweep](sweep.png)

A small area preference improves over both unrestricted k=5 and hard gating; stronger weights worsen the scores. This supports letting strong visual matches survive an uncertain area prediction on this development sample. No additional λ search was run after inspecting these results.

## Verification and limits

All saved candidate scores independently recompute; 70 sampled ranking/medoid calculations pass; the previous hard-gate predictions reproduce exactly; the classifier hash is unchanged. The protocol was saved before scoring. The fresh 1,000-image holdout remains unencoded and unscored, and the official test was not rescored. This is seven-way selection on a repeatedly used development validation set, so the improvement needs a fresh check. Repeated training sequences, uneven fresh-holdout geography and unknown external encoder pretraining overlap remain limitations.

Next recommendation: freeze the selected soft candidate and evaluation protocol, then compare it with the fixed hard gate on the reserved holdout before further tuning.

Artifacts: protocol.json, metrics.json, verification.json, validation_predictions.npz (all seven configurations plus hard-gate predictions), validation_area_probabilities.npy, and data/models/soft_weighting_v1.joblib. Run scripts/soft_weighting_v1.py explicitly to train no new weights and score development; completed runs are protected against overwrite. Run scripts/report_soft_weighting_v1.py to verify/render existing artifacts. Notebook Run All remains read-only.
