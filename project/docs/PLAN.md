**Final frozen-model test evaluation — 16 December:** `full_expansion_v1`, 58,491 references, all 1,816 official-test photos: median 44.7 km, mean 116.8 km, P90 333.6 km; 36.23% / 52.59% / 66.13% within 25 / 50 / 100 km. Same-photo original model median 99.7 km; paired final-minus-original median difference −54.9 km, approximate sequence-bootstrap 95% interval [−68.7, −43.5]. Previously used test set, no new tuning; not pristine unseen evidence. Model hash unchanged, all 2,000 development predictions reproduced, all test distances independently checked, no shared IDs/sequences and minimum reference separation above 1 km. Results in `results/full_model_test_v1`; notebook Run All passed and How It Works updated.

**Test-photo demo update — 16 December:** each new game now draws five random photos from all 1,816 mainland official-test images, without repeats or reuse of the preceding game’s photos. Model remains frozen. Reset the hosted demo after deployment to replace an already-open development-photo game. Worker accepts metadata-free JPEGs as well as older PNGs. How It Works and presentation notes updated.

# Project plan and progress

Last updated: 16 December 2026.

## Resume here

**Presentation version — 16 December:** notebook rewritten up front as a measured experiment progression with cohort/model identities separated; original computation cells preserved and executed. Five-round game includes reference-map pins and early finish. `/how-it-works` and PRESENTATION_GUIDE.md explain the model, saved evidence, game architecture and questions. Local and hosted five-round live-GPU and explanation-page checks passed; deployed for the presentation.

**Retrieved-reference explanation deployed — 16 December:** optional host-only **Why this guess?** panel after Reveal shows five exact predictor reference photos, cosine scores and selected-location highlight; all images enlarge. Updated worker uploads metadata-free JPEG previews to private Supabase storage, outside polled game state. Local/hosted live rehearsals and 14 tests passed, including reveal gating, player denial and Reset isolation. No model change.

**Single-demo UX update — 16 December:** rooms/codes removed from joining and worker pairing. Fixed `/play` link; confirmed Reset rotates internal session IDs, clears guesses/players and draws 3 photos from a geographically spread 30-photo development pool without repeats or reuse of the previous set. Full-screen phone photo viewer supports pinch/pan and preserves draft map pins. Local and hosted live-GPU rehearsals and 11 tests passed; update is deployed.

**Hosted game verified — 16 December:** https://donde-game.vercel.app/ is live on Vercel with real Supabase state. Hosted browser rehearsal passed: two independent phones, three rounds and three live laptop MPS predictions, plus authorization/reconnect/hidden-guess checks. Use the private production worker env file; see `results/game_v1/hosted_verification.json` and SESSION_TODO.md. Next: public-flow review, classroom rehearsal and report/presentation.

**Supabase verified — 16 December:** production configuration and separate laptop-worker secret are saved privately in ignored environment files. Real Supabase REST read/write and conditional-version checks passed; temporary test row removed. Next: Vercel import (`project/game`), production environment import, deployment and hosted rehearsal.

**Local game ready — 15 December:** `game/` contains the separate projector/phone views and `scripts/game_worker.py` runs the model live via outbound jobs. Local production-build rehearsal passed: two independent phones, three rounds and three real MPS predictions; 9 rule/concurrency tests passed. Supabase migration and storage adapter are prepared but hosted Supabase/Vercel are not configured. User requested local first. Resume with [SESSION_TODO.md](SESSION_TODO.md).

**Predictor ready — 15 December:** `predictor.py` exposes photo/Pillow-image inference, batches, cached embeddings and a JSON CLI. Default: 58,491-reference `full_expansion_v1`; previous soft model supported. All 4,000 saved development predictions and five-neighbour IDs reproduced exactly; 16 raw-photo checks passed. No refit or new evaluation. See [predictor interface](PREDICTOR.md) and `results/predictor_v1/verification.json`. Next: implement the demo using the user’s requested interaction design.

**Latest milestone — 14 December:** fixed all-eligible expansion completed with 58,491 training references. Development median/mean 36.5/120.0 km versus 37.4/124.1 km for the fixed 26,396-reference soft model. No tuning; held-out sequences and >=1 km buffers preserved against all three evaluation sets. Reserved holdout and official test not rescored. See [full expansion report](../results/full_expansion_v1/README.md).


**Previous evaluation milestone (11 December):** completed the fixed three-model comparison on the previously reserved 1,000-image holdout. Median/mean: original hard **52.1/152.1 km**, expanded hard **27.8/115.4 km**, expanded soft λ=0.005 **21.2/103.7 km**. Soft is 53.5% within 25 km and 74.7% within 100 km. No model refit, retuning or selection from outcomes. Holdout is now exposed; uneven geography limits generalization. Development soft score remains 37.4/124.1 km. Earlier original-model official test remains 99.7/169.0 km; not rescored.

**Next step:** review the local game, then configure Supabase/Vercel and rehearse the hosted version; prepare the course report. The latest candidate is `data/models/full_expansion_v1.joblib`; the previous 26,396-reference soft model remains preserved. The latest candidate has development results only. Preserve development, reserved-holdout and earlier official-test results as separate evaluations with their model/reference identities. No automatic tuning from the holdout; future reuse must be acknowledged.

Read this file for current decisions and outstanding work, [VISION.md](VISION.md) for the initial scope, and [main.ipynb](../main.ipynb) for results and analysis. Refer to saved artifacts before repeating work. Existing embeddings can be indexed by the split; re-extraction is unnecessary.

## Agreed direction

- Input: one street-level photograph known to come from mainland Spain.
- Output: coordinates. Regions/H3 are fallback formulations if coordinate methods prove inadequate on validation data.
- Data: OSV-5M; exclude islands, Ceuta and Melilla. Mainland Spain is the working scope; Catalunya was considered as a smaller development option.
- Course emphasis: classical baselines and CNN representations; CNN training/fine-tuning as time permits. CLIP/DINO are optional extensions.
- Only pixels enter predictors. Coordinates are labels; other metadata supports selection, splitting and analysis.
- Work locally first. Frozen extraction and partial ResNet18 training have now been benchmarked on the M4 Pro / 24 GB unified-memory Mac; this comparison is feasible locally.
- Keep official test data for final evaluation. Fit scalers/PCA and all other learned preprocessing on training rows only; retrieval indexes also contain training rows only.

## Plan and milestones

### 1. Establish data and compute feasibility — complete

- [x] Record initial vision.
- [x] Audit mainland availability: 89,665 official-training / 1,816 official-test images, all 15 mainland communities.
- [x] Match selected image IDs to archives; verify selective HTTP byte-range downloads.
- [x] Freeze a geographically distributed 10,000-image training pilot with unique capture sequences.
- [x] Download the pilot: 425.2 MB JPEGs; approximately 266 seconds across trial and main run; all checksums passed.
- [x] Benchmark frozen ResNet18 extraction locally: 10,000 images in 29.4 seconds on MPS, about 340 images/sec.
- [x] Cache and verify aligned embeddings: 10,000 × 512 float32, 20.48 MB.
- [x] Create and execute the main notebook with saved outputs.

Evidence: [DATA_AUDIT.md](DATA_AUDIT.md), [PILOT_BENCHMARK.md](PILOT_BENCHMARK.md), `audit/pilot_manifest.csv`, `audit/pilot_selection.json`.

### 2. Establish validation — complete

- [x] Discuss random, buffered, blocked and large-region holdouts.
- [x] Measure individual-image 80/20 sampling with a 1 km buffer; no whole blocks held out.
- [x] Save row assignments, parameters, source-manifest hash, distance checks and regional counts.
- [x] Add trial results and map to the notebook.
- [x] Adopt and record split_v1 before fitting models; independently recompute the 1 km separation and preserve exact trial assignments.
- [x] Use WGS84 AEQD centred at 40°N, 3°W, east/north kilometers; inverse-transform predictions to latitude/longitude for geographic evaluation.

Frozen split v1 (seed `20261211`): proportional validation allocation by autonomous community, random individual images within each region. Start with 8,000 candidate training / 2,000 validation images. Remove candidate training images less than 1 km from any validation image, using spherical haversine distance.

| Role | Images |
|---|---:|
| Retained training | 6,396 |
| Validation | 2,000 |
| Excluded by buffer | 1,604 |

The buffer removes 20.05% of candidate training. All 15 communities remain in both retained sets. Median validation-to-nearest-training distance: 2.03 km; minimum: 1.000178 km. Excluded images and their embeddings remain on disk.

Canonical artifacts: `audit/split_v1.csv`, `audit/split_v1.json`; status **frozen**. The original `audit/trial_80_20_1km.*` files are historical trial evidence; assignments were adopted unchanged. `scripts/freeze_split.py` verifies hashes, row alignment and buffer distances, and refuses conflicting overwrites.

### 3. Complete the first end-to-end modeling loop — complete

- [x] Define shared geographic-distance evaluation: median km, mean km, fractions within 25/50/100 km, and runtime.
- [x] Fit a constant-location baseline using training coordinates only.
- [x] Evaluate nearest-neighbor retrieval on frozen CNN embeddings, returning training-photo coordinates.
- [x] Fit ridge regression from frozen CNN embeddings to metric coordinates.
- [x] Save configurations, predictions, validation scores and timings for all models.
- [x] Add results to the notebook experiment register and update its opening summary.
- [x] Inspect geographic error maps, regional counts/scores and representative successes/failures.

The first end-to-end loop is complete. These fixed baselines use the same 2,000 validation photos and no test data; hyperparameters were not tuned.

| Model | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|
| Constant training mean | 314.8 | 316.3 | 0.15% | 1.95% | 5.45% |
| 1-NN · cosine ResNet18 | 305.2 | 328.2 | 15.10% | 20.10% | 27.30% |
| Ridge · standardized ResNet18 | 281.7 | 297.5 | 0.35% | 1.75% | 7.95% |

Ridge uses train-only StandardScaler and alpha=1, with projected coordinate targets. The constant predicts the mean projected training coordinate; retrieval returns the most similar retained training image by cosine distance. All output coordinates are evaluated without clipping or snapping.

**Interpretation:** ridge reduces aggregate error modestly but rarely localizes closely. Retrieval has substantially more close matches and a much larger failure tail; its mean is worse than the constant baseline. First inspected maps and smallest/median/largest-error retrieval pairs are in the notebook. These are one-split development results, not final test scores.

Evidence: [baseline report](../results/baselines_v1/README.md), `results/baselines_v1/metrics.json`, `validation_predictions.csv`, error maps/CDF and retrieval examples. Script: `scripts/run_baselines.py`; fitted models: `data/models/baselines_v1.joblib`.


### 4. Extend the experiments — in progress

- [x] Compare training-only 30/60-area classification, top-1/top-3 gating and full k/aggregation retrieval grid on cached StreetCLIP.

- [x] Benchmark/extract pinned StreetCLIP and compare the same eight-alpha ridge and full five-k/three-aggregation grids.

- [x] Run the eight-alpha ridge sweep; retain the frozen split and report validation selection explicitly.
- [x] Sweep k=1/3/5/10/20 with uniform mean, inverse-distance mean and inverse-distance geographic medoid on original embeddings.

- [ ] Compare downsampled pixels + PCA + ridge/kNN with CNN features.
- [x] Train one small MLP on the same frozen embeddings; save learning curves, selected checkpoint and training/validation predictions.
- [ ] Examine regression ambiguity and whether a robust loss helps a neural coordinate predictor.
- [x] Benchmark image-training speed and compare frozen ResNet18 against layer4 fine-tuning with a matched head/schedule.
- [ ] If time permits, compare pretrained initialization with the same CNN architecture trained from scratch.
- [ ] Expand training data only if pilot results or learning curves justify it.

#### Completed follow-up: ridge sweep and MLP

| Model | Train median km | Validation median km | Validation mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|---:|
| Original ridge alpha=1 | 253.9 | 281.7 | 297.5 | 0.35% | 7.95% |
| Selected ridge alpha=1,000 | 263.4 | 277.4 | 291.0 | 0.55% | 8.05% |
| MLP selected checkpoint | 45.4 | 251.1 | 277.8 | 1.40% | 13.50% |

Predeclared ridge alphas: 0.01, 0.1, 1, 10, 100, 1,000, 10,000, 100,000. Select by validation median geographic error; alpha=1 reproduces the original baseline. The sweep adds only about 1.5% median improvement over alpha=1.

MLP: 512→256→64→2, ReLU/dropout 0.1; AdamW lr=0.001, weight decay=0.0001, batch 128, seed 20261211. Train-only feature scaling and target centering/isotropic scaling. Maximum 200 epochs, patience 25, checkpoint selected by validation median geographic error. One MPS run: 112 epochs completed, best epoch 87; training and per-epoch evaluation took about 9.1 seconds (setup/loading excluded).

**Finding:** nonlinear prediction improves validation median error but fits training much more strongly. The 45.4 km training versus 251.1 km validation median indicates substantial overfitting in this setup. Representation quality, data size, regularization and ambiguity remain possible contributors; these runs do not isolate one cause. Original retrieval remains stronger on close-match rates. These are validation-selected development results, not final test estimates.

Evidence: [embedding-model comparison](../results/embedding_comparison_v1/README.md), `results/ridge_sweep_v1/metrics.json`, `results/mlp_v1/metrics.json`, aligned train/validation prediction CSVs, saved models and `results/embedding_comparison_v1/verification.json`. Original baseline artifacts remain unchanged.

#### Completed comparison: frozen versus partial ResNet18

Full-image benchmark on MPS (batch 64): **323.2 images/sec frozen**, **311.8 images/sec partial**, including JPEG decode/preprocessing, forward/backward and AdamW update; two warmup steps and validation excluded. Estimated training-only passes: 19.8 and 20.5 seconds. Batch 64 selected by partial throughput before score evaluation.

Controlled design: same pretrained encoder, fixed train-only feature standardization and Linear(512,2) head, same split/preprocessing/AEQD targets/MSE/shuffle. Fixed five-epoch shared head warmup (lr=0.001), then fork with reset optimizer states. Head lr=0.0001 in both; partial layer4 convolution lr=0.00001. AdamW weight decay=0.0001; maximum 20 epochs, patience=5, select validation median, seed 20261211. All BN statistics and affine parameters frozen.

| Arm | Train median km | Validation median km | Validation mean km | Within 25 km | Within 100 km | Selected epoch |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 262.2 | 277.9 | 292.2 | 0.80% | 8.15% | 5 |
| partial | 166.6 | 255.4 | 277.8 | 0.80% | 11.75% | 6 |

Exact caching of the deterministic prefix through layer3 reduces repeated compute: 1.685 GB float32 cache built in 27.3 seconds, pooled feature maximum difference from original cache 0.0. Frozen optimization uses existing equivalent pooled embeddings; partial optimization still updates layer4 convolutions. Cached comparison wall time: 0.92 seconds frozen (10 epochs) and 61.32 seconds partial (11 epochs), plus 0.63 seconds shared warmup; setup/cache/export excluded. These cached timings are not full-image throughput.

**Finding:** partial adaptation improves its matched frozen control by about 8.1% median error, but does not beat the earlier MLP's 251.1 km median. Close localization remains weak. Training keeps improving after validation's best epoch 6. Layer4 includes about 8.39 million trainable weights, so this remains a high-capacity experiment. Only one conservative schedule/seed was tried; this is not evidence that every fine-tuning strategy fails.

Checks confirm identical initialization and validation rows, fixed prefix/BN buffers, changes restricted to declared trainable weights, metric recomputation and raw-image prediction agreement with cache-based checkpoint outputs. A preliminary timer-instrumentation attempt was stopped and archived; the selected comparison was rerun with corrected timers and unchanged settings.

Evidence: [ResNet comparison report](../results/resnet_comparison_v1/README.md), `training_benchmark.json`, `metrics.json`, `verification.json`, learning curves, aligned prediction CSVs and full-image-capable selected checkpoints. All earlier baseline/MLP artifacts remain preserved.

#### Completed retrieval sweep

Predeclared 5 k values × 3 aggregation methods, using original frozen ResNet18 features, cosine distance and the unchanged retained-training reference set. Primary selection remains validation median; best mean is an additional explicitly labeled summary.

| Candidate | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| Original 1-NN | 305.2 | 328.2 | 15.10% | 27.30% |
| Median-selected k=10 weighted coordinate mean | 260.6 | 277.9 | 1.60% | 13.75% |
| Best tested mean: k=20 weighted geographic medoid | 271.8 | 276.6 | 9.00% | 23.30% |

**Finding:** choosing more neighbors helps mean/median error. Weighted medoid reduces retrieval mean about 15.7% while retaining 9% within 25 km; coordinate averaging loses more close matches. Mean-best retrieval is only marginally lower mean than the previous neural models; localization is still weak. The MLP remains best median. These are validation-selected, small-grid results; k=20 being mean-best at the grid boundary does not establish a global optimum.

Evidence: [kNN sweep](../results/knn_sweep_v1/README.md), complete metrics/grid and all 30,000 validation predictions, verification, saved neighbor index and row/distance arrays. Script: `scripts/knn_sweep.py`. No new encoder or test evaluation.

#### Completed representation comparison: StreetCLIP

Pinned `geolocal/StreetCLIP` revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`; frozen vision encoder/projected 768-dimensional float32 features, official 336-pixel preprocessing. Same 10,000 pilot images and unchanged split v1. Full extraction took 826.2 seconds (12.10 images/sec); cache 30.72 MB. Original ResNet18 caches/models remain preserved.

Repeat the same eight ridge alphas and kNN k=1/3/5/10/20 with uniform mean, inverse-distance mean and inverse-distance geographic medoid. Do not assume k=1. Selection stays validation median; best mean is separately reported.

| StreetCLIP selection | Configuration | Median km | Mean km | Within 25 km | Within 100 km |
|---|---|---:|---:|---:|---:|
| Ridge by median | alpha=100.0 | 183.6 | 209.1 | 1.30% | 18.15% |
| kNN by median | k=1 uniform mean | 89.9 | 195.3 | 31.65% | 51.50% |
| kNN best tested mean | k=10 distance-weighted medoid | 101.6 | 163.6 | 25.30% | 49.75% |

Median-selected StreetCLIP kNN changes median error by 65.5% lower versus median-selected ResNet18 kNN; matched-setting tables and error maps are in the notebook/report. This changes architecture, capacity, input resolution and pretraining together, so it is a representation-package comparison, not an architecture-only ablation. StreetCLIP's geotagged pretraining data are unreleased; overlap cannot be ruled out. All scores are validation-tuned development estimates; no official-test evaluation.

Evidence: [StreetCLIP report](../results/streetclip_v1/README.md), pinned model revision/checkpoint checksum, extraction timings/cache checksum, complete ridge/kNN grids and predictions, selected models and verification. Scripts: `extract_streetclip.py`, `evaluate_streetclip.py`, `report_streetclip.py`.

#### Completed hybrid: geographic classification → retrieval

Train-only k-means on AEQD coordinates (30/60 areas, n_init=10, seed 20261211); training-only StandardScaler + multinomial logistic regression on StreetCLIP (C=1, lbfgs, max_iter=1000, tol=1e-4). Both fits converged. Predict top-1/top-3 areas from image embeddings, then retrieve inside their union. Sweep five k values and three aggregations: 60 candidates total. Output remains coordinates; validation split and encoder unchanged.

| Selection | Configuration | Median km | Mean km | Within 25 km | Within 100 km |
|---|---|---:|---:|---:|---:|
| Hybrid lowest median | 60 areas / top 3 / k=5 weighted medoid | 58.9 | 147.7 | 32.15% | 59.95% |
| Hybrid lowest mean | 30 areas / top 3 / k=3 weighted medoid | 60.4 | 146.9 | 32.75% | 59.85% |

Versus unrestricted tuned StreetCLIP: median 89.9→58.9 km (34.5% lower); mean 163.6→146.9 km (10.3% lower), using each objective's selected candidate. Top-three gates beat forcing one area in this grid. Classifier train top-1 is 100%, while validation top-1/top-3 is 43.8%/69.8% for 30 areas and 38.6%/62.6% for 60. Probabilities are not calibrated; artificial label boundaries mean area recall differs from physical distance accuracy.

Coordinates of validation images assign diagnostic labels only, not gates. Every retrieval candidate is retained training in the model's predicted area union; small-pool handling never falls back outside the gate (no query needed reduced k here). Checks verify split/provenance, train-only models/scalers, reproduced gate probabilities, all candidate metrics, independent distance samples and medoid reference membership.

These are selected results from 60 candidates on repeatedly used validation. The two selected hybrids differ by only 1.5 km median; that is not strong evidence of a stable ranking. Official-test evaluation remains necessary, and StreetCLIP pretraining overlap remains unknown.

Evidence: [hybrid report](../results/hybrid_geolocation_v1/README.md), complete metrics/grid, all 120,000 predictions in a compressed array, selected CSVs, saved models/neighbor gates and verification. Scripts: `hybrid_geolocation.py`, `report_hybrid_geolocation.py`. No new extraction or test evaluation.

Optional robustness checks: a larger buffer, multiple spatial splits, whole-area holdouts and creator effects. Optional representation comparison: CLIP or DINO. These are not requirements for the first complete result.

### 5. Final evaluation and delivery — test/local demo complete; hosted rehearsal/report pending

- [x] Lock the declared median-selected 60-area/top-3/k=5 medoid before test scoring; model/package/protocol hashes saved.
- [x] Download/CRC-verify all 1,816 official mainland test JPEGs (three cached, 1,813 new; 37.5 sec) and extract pinned StreetCLIP features (140.3 sec).
- [x] Audit locked reference/test separation: no shared IDs/sequences, minimum 1.002363 km, median 3.74 km; all pass 1 km. Keep the existing fitted model/reference set, without adding validation/excluded images.
- [x] Score the locked model and two predeclared fixed references on all test images; verify saved outputs and approximate sequence-group uncertainty intervals.
- [x] Prepare [PRELIMINARY_PRESENTATION.md](PRELIMINARY_PRESENTATION.md) with implemented/planned pipeline diagrams, experimental evidence, actual examples and proposed roadmap; final submission still pending.
- [ ] Prepare submission-ready course report: consolidate the completed experiment/test reports, method, comparisons, errors, limitations and compute costs.
- [x] Build and rehearse the local multiplayer photo/map demo with live model inference.
- [x] Configure Supabase/Vercel and pass a hosted browser rehearsal with two phones and live laptop predictions.
- [ ] Rehearse on actual phones and classroom internet before presenting.

#### Official-test outcome (locked model; no test-driven choice)

| Fixed method | Test median km | Test mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| Locked hybrid: 60 areas / top 3 / k=5 | 99.7 | 169.0 | 20.76% | 50.06% |
| Fixed unrestricted StreetCLIP 1-NN | 150.3 | 219.9 | 19.93% | 40.25% |
| Fixed unrestricted StreetCLIP k=10 medoid | 149.2 | 197.5 | 13.99% | 37.33% |

Validation-to-test gap is material: the same locked hybrid goes from 58.9/147.7 km median/mean to 99.7/169.0 km. Both references also worsen; coverage/distribution and validation-selection effects are plausible contributors, not isolated causes. Test geometry differs (median nearest reference 3.74 km vs 2.03 km validation).

Before official scoring, the frozen inference code reproduced all 2,000 validation predictions for all three methods. Test preparation and score verification passed. Analysis plan preceded scoring: 1,000 capture-sequence-group bootstrap resamples over 1,141 sequences; approximate hybrid 95% intervals are 86.8–114.5 km median and 158.8–180.0 km mean. Spatial/creator dependence and external StreetCLIP pretraining overlap remain limitations.

No refitting on all 10k data and no substitution of the 30-area candidate after testing. `results/final_test_v1/protocol.json` and `analysis_plan.json` preserve pre-scoring decisions; the selected model is `data/models/final_geolocation_v1.joblib`. [Official-test report](../results/final_test_v1/README.md) and notebook contain all fixed-reference results, regional errors, intervals and maps.

## Decisions and their evolution

| Topic | Current decision | Earlier alternative / remaining caveat |
|---|---|---|
| Target | Coordinates; hybrid geographic-cluster classification → retrieval now tested | Direct regression remains a baseline; H3 has not been used |
| Geography | Mainland Spain | Catalunya remains a smaller optional subset |
| Representation | Frozen pretrained ResNet18 first | CNN training/fine-tuning later; CLIP/DINO stretch |
| Validation | Frozen split_v1: proportional individual-image holdout + 1 km buffer | Block holdouts were discussed, not adopted; do not change the split based on baseline scores |
| Sampling cells | 0.25° latitude/longitude cells spread pilot coverage | These are neither prediction classes nor mandatory validation blocks |
| Compute | Local for current stage | GPU rental only if later measured workloads justify it |

## Open questions and methodological cautions

- Current submission deadline and remaining experiment budget have not been confirmed. The earlier “2.5 weeks remaining” statement was historical, not a current deadline.
- Choose later neural loss and tuning ranges. Initial metric projection and ridge preprocessing are recorded in baseline artifacts.
- The user adopted the 1,604-image training exclusion when freezing split_v1. Excluded photos remain available for later explicitly documented final refitting, subject to test-separation rules.
- Mainland selection uses metadata labels and coordinate bounds, not a precise coastline polygon; inspect edge cases before final dataset freeze.
- Selected official train/test have no shared IDs or capture sequences; creators overlap and sequences repeat within the full splits. The locked 6,396-reference/1,816-test pair now independently passes 1 km separation. The complete global dataset and external pretraining are not audited by this check.
- The pilot is geographically spread, not a population-weighted sample. Buffering further changes training coverage. A 1 km gap does not ensure complete visual independence.
- Official-test evaluation is now complete for the locked model. Do not use it to retune, switch candidates or change filters and still call it independent. Preserve the initial split and record any future evaluation design separately.

## Artifact map

| Artifact | Role |
|---|---|
| `main.ipynb` | Current narrative, results tables, figures and experiment register |
| `PRELIMINARY_PRESENTATION.md`, `presentation_assets/` | Preliminary presentation narrative, diagrams, measured comparisons and labelled future demo concept |
| `audit/pilot_manifest.csv` | Frozen pilot IDs, coordinates, sequences, archive offsets and checksums |
| `audit/dataset_provenance.json` | Observed OSV-5M dataset revision |
| `data/images/train/<id>.jpg` | Downloaded images, ignored by Git |
| `data/embeddings/pilot_resnet18_imagenet1k_v1.npy` | Cached features in frozen manifest order |
| `data/embeddings/pilot_ids.csv` | Aligned image IDs and coordinate labels |
| `audit/split_v1.csv`, `audit/split_v1.json` | Frozen split roles, pilot-row indices and hashes |
| `audit/trial_80_20_1km.*` | Historical trial measurements; same assignments as adopted split |
| `results/baselines_v1/` | Preserved initial fixed baseline results |
| `results/ridge_sweep_v1/`, `results/mlp_v1/` | Follow-up configs, full sweep/epoch histories, predictions and scores |
| `results/embedding_comparison_v1/` | Embedding-head learning curves and comparison |
| `results/final_test_v1/` | Locked protocol, test preparation, geometry, all official scores/predictions/intervals and verification |
| `data/models/final_geolocation_v1.joblib` | Reported fitted model and fixed reference feature/GPS package |
| `data/embeddings/test_streetclip*` | Official-test feature cache and aligned ID/coordinate table |
| `results/hybrid_geolocation_v1/` | Area classification/gating diagnostics, all 60 candidates/predictions, report and verification |
| `data/models/hybrid_geolocation_v1.joblib` | Training geographic clusters/classifiers and selected hybrid settings |
| `results/streetclip_v1/` | Pinned representation, extraction benchmarks, matching grids, predictions and verification |
| `data/embeddings/pilot_streetclip*` | Separate StreetCLIP feature cache and aligned ID/coordinate table |
| `results/knn_sweep_v1/` | Complete k/aggregation grid, predictions, curves and verification |
| `results/resnet_comparison_v1/` | Image-training benchmark, paired fine-tuning results, curves and verification |
| `data/activations/resnet18_layer3_split_v1.*` | Exact frozen-prefix cache and row/provenance metadata |
| `data/models/resnet_comparison_v1_*.pt` | Common warmup and selected full-image inference checkpoints |
| `data/models/baselines_v1.joblib` | Fitted baselines, training reference indices and projection |
| `scripts/` | Reproducible selection, downloading, extraction, audit and reporting code |
| `requirements-lock.txt`, `.venv/` | Recorded dependencies and local execution environment |

## Keeping this plan current

After a meaningful milestone or decision, update the resume paragraph, checklist and decision table. Update the notebook's opening summary and experiment register when results change. Keep exact measurements/configurations in artifacts and link to them here. Preserve superseded decisions briefly where they explain the current direction; do not mark planned or trial work as complete.


## Data expansion v2 — complete (development comparison)

- [x] Validation-only retrieval diagnostics: unrestricted top20 includes a within25km reference for73.05% of queries, versus31.65% at top1; these are oracle candidate diagnostics, not model scores.
- [x] Audit the gate: it removes every within25km training reference for29.41% of queries that have one.
- [x] Freeze fresh1,000-image holdout from unused sequences, >=1km from all original pilot images; exclude their entire sequences from training.
- [x] Freeze20,000 additions, geographic round robin, up to4 training images per sequence, disjoint from both heldout sequence sets and >=1km from both. Only19,556 source sequences exist; after buffering cap3 falls800 additions short.
- [x] Download21,000 additional/holdout images with checksums.
- [x] Extract20,000 additional training StreetCLIP features with pinned settings.
- [x] Compare6,396 /16,396 /26,396 training references on original2,000 validation images: fixed K60/top3/k5medoid and fixed1NN/k10medoid references.
- [x] Verify and add results to notebook.
- [x] Select soft weighting on development validation, then freeze and score reserved holdout in holdout_comparison_v1; official test not reused.

Frozen protocol/manifests: `results/data_expansion_v2/protocol.json`, `additional_training.csv`, `fresh_holdout.csv`. New holdout is outside the30k development corpus. Sampling changes from unique training sequences to capped repeats, so size and within-sequence diversity effects are not separated.

Fresh holdout region counts are uneven (Murcia2, Castilla-La Mancha4, Catalonia235/1,000); aggregate scores describe this selected sample, not population-representative Spain performance. Both larger training sets contain12,580 unique sequences, so the final10k additions add views rather than new sequences.

### Expansion outcomes (development only)

| References | Method | Median km | Mean km | Within100km |
|---:|---|---:|---:|---:|
| 6,396 | hybrid | 58.9 | 147.7 | 60.0% |
| 6,396 | streetclip_1nn | 89.9 | 195.3 | 51.5% |
| 6,396 | streetclip_k10_medoid | 101.6 | 163.6 | 49.8% |
| 16,396 | hybrid | 49.2 | 140.0 | 63.4% |
| 16,396 | streetclip_1nn | 64.7 | 175.6 | 56.0% |
| 16,396 | streetclip_k10_medoid | 70.9 | 152.0 | 56.1% |
| 26,396 | hybrid | 44.1 | 135.6 | 64.2% |
| 26,396 | streetclip_1nn | 56.3 | 167.6 | 58.7% |
| 26,396 | streetclip_k10_medoid | 59.9 | 147.4 | 58.9% |

Download: 526.1s, 917.9MB, no failures. Additional StreetCLIP extraction: 1624.2s. Verification passed; original-size hybrid score reproduced. Fresh holdout and official test were not scored. Report: [data expansion v2](../results/data_expansion_v2/README.md).


## Soft geographic weighting v1 — complete (development only)

- [x] Predeclare λ values 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 before scoring.
- [x] Reuse saved expanded 60-area model and embeddings; change neighbour ranking only.
- [x] Score every training reference by cosine similarity + λ log(max(area probability, 1e-12)); keep k=5 and medoid weights based on original cosine distances.
- [x] Reproduce all hard-gate predictions; λ=0 supplies matched unrestricted k=5 control.
- [x] Save all candidate predictions/neighbours, selected package, report and verification.
- [x] Update and execute read-only results notebook.
- [x] Freeze a new evaluation protocol and score reserved holdout in the subsequent holdout_comparison_v1 experiment.

| Method / λ | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| Hard top-3 | 44.1 | 135.6 | 39.6% | 64.2% |
| 0 | 53.7 | 150.8 | 37.0% | 59.8% |
| 0.005 | 37.4 | 124.1 | 42.0% | 66.8% |
| 0.01 | 42.5 | 132.7 | 40.0% | 64.4% |
| 0.02 | 48.4 | 142.9 | 37.4% | 61.8% |
| 0.05 | 55.6 | 149.9 | 36.1% | 60.2% |
| 0.1 | 57.9 | 153.1 | 35.5% | 59.5% |
| 0.2 | 59.5 | 155.1 | 35.0% | 59.1% |

Selected λ=0.005: median improves 15.1%, mean improves 8.5% versus the hard gate. A small coefficient is meaningful on the log-probability scale: probabilities 0.5 vs 0.001 differ by about 0.031 cosine-score units at λ=0.005. Stronger weights worsen validation results; no follow-up fine grid was run.

Checks: all candidate metrics recomputed; 70 independent sampled ranking/medoid checks passed; hard predictions reproduced; saved area model hash unchanged. Fresh holdout remains unencoded/unscored; official test was not rescored. These are seven-way selection results on reused validation and need a fresh check. Reference sampling and external-pretraining limitations remain.

Artifacts: [soft-weighting report](../results/soft_weighting_v1/README.md), `results/soft_weighting_v1/`, `data/models/soft_weighting_v1.joblib`. Scripts: `soft_weighting_v1.py`, `report_soft_weighting_v1.py`, `update_notebook_soft_weighting_v1.py`.


## Reserved-holdout comparison v1 — complete

- [x] Freeze three models and paired analysis before scoring; preserve hashes and λ=0.005.
- [x] Verify all 1,000 JPEG checksums/sizes; no training ID/sequence overlap; >=1km separation.
- [x] Encode reserved images with same pinned StreetCLIP; reproduce all development predictions for all three models before holdout inference.
- [x] Score the same 1,000 images for all models without refit or retuning.
- [x] Compute paired 2,000-resample bootstrap intervals; save all predictions and bootstrap metrics.
- [x] Independently verify metrics, selected references, intervals and sampled distances/draws; check original official-test model/cache unchanged.
- [x] Update and execute the read-only notebook.

| Fixed model | Holdout median km | Mean km | P90 km | Within25km | Within100km |
|---|---:|---:|---:|---:|---:|
| Original hard · 6,396 | 52.1 | 152.1 | 480.0 | 35.0% | 61.0% |
| Expanded hard · 26,396 | 27.8 | 115.4 | 393.2 | 47.9% | 71.4% |
| Expanded soft λ=0.005 · 26,396 | 21.2 | 103.7 | 384.5 | 53.5% | 74.7% |

Soft minus expanded-hard median: **-6.7 km**, approximate paired 95% bootstrap interval **[-9.9, -3.5] km**; mean difference -11.7 km. Both data expansion and soft ranking benefits persist on this sample. Soft-model P90 improvement remains uncertain (interval crosses zero).

Holdout geography is uneven (Catalonia235, Murcia2, Castilla-La Mancha4); scores describe this selected sample, not population-representative Spain. Capture-sequence bootstrap does not capture all spatial/photographer dependence. Minimum expanded-training gap1.000017km, no shared sequences or IDs. Encoder pretraining overlap remains unknown. The previously reserved holdout is now exposed; no model change followed scoring. The older original-model official test99.7/169.0km must not be attributed to the expanded soft model.

Extraction: 77.6s for1,000 images. All3,000 predictions and metrics verified; model hashes unchanged. Original official-test model and feature cache unchanged.

Artifacts: [reserved-holdout report](../results/holdout_comparison_v1/README.md), `results/holdout_comparison_v1/`, `data/embeddings/holdout_v1_streetclip.npy` and IDs. Scripts: `lock_holdout_v1.py`, `extract_holdout_v1.py`, `evaluate_holdout_v1.py`, `report_holdout_v1.py`, `update_notebook_holdout_v1.py`.

## Topics saved for later discussion

- [ ] Discuss image augmentation from class in a later session; user explicitly deferred this discussion. No augmentation experiment authorized or run yet.


## All-eligible mainland expansion v1 — complete

| Fixed soft-weighting model | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| 26,396 references | 37.4 | 124.1 | 42.05% | 66.80% |
| 58,491 references | 36.5 | 120.0 | 42.05% | 68.55% |

Same fixed method, new clusters/classifier and larger reference pool. Development-only comparison; no new independent test estimate. See [report](../results/full_expansion_v1/README.md), protocol and verification. Training references have no IDs/sequences in common with any evaluation cohort and >=1 km separation. Current and earlier packages are preserved; decide demo default explicitly.
