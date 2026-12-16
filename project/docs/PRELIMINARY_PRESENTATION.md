# Can a photograph tell us where we are in Spain?

## Preliminary presentation · 11 December 2026

**Single-image visual geolocation in mainland Spain**  
A measured ML study, with a planned human-versus-model map game.

**Current position:** the modeling pipeline works, the main comparisons are recorded, and the final demonstration interface is still to be built.

> Our current model reaches **37.4 km median error on development validation** and **21.2 km on a separate, geographically uneven 1,000-image holdout**. These are different samples—not interchangeable estimates of accuracy across Spain.

**Reading this draft:** each numbered section is a presentation segment. Diagrams labelled *current* describe implemented experiments; diagrams labelled *planned* describe future work. Figures use local relative paths: keep the project’s `presentation_assets/`, `results/` and `audit/` directories alongside `docs/` when sharing the project. This is a preliminary narrative, not the finished course submission.

---

## 01 · The question and the finished experience

**Given one street-level photograph known to come from mainland Spain, predict latitude and longitude.**

The model must infer location from visual clues: landscape, road appearance, architecture and other patterns represented in the photograph. We have not established which specific clues drive its decisions.

| Input | Output | How we judge it |
|---|---|---|
| One RGB photograph; mainland Spain is known | One geographic coordinate | Distance between predicted and true coordinates |

When ready, a person will see a photo, guess its location on a map, then compare their error with the model's error.

![Planned three-step game: see a photo, place a pin, reveal locations and errors](../presentation_assets/planned_demo.png)

*Planned UI concept, not a screenshot of a working app. The example uses an actual held-out prediction and an illustrative human guess.*

**Scope:** this is mainland-Spain geolocation, not worldwide country recognition, street-address identification or a claim that every scene is uniquely locatable.

---

## 02 · Where the images come from—and how we obtain only what we need

We audited [OpenStreetView-5M](https://osv5m.github.io/) and identified:

| Available mainland subset | Images |
|---|---:|
| Official training split | 89,665 |
| Official test split | 1,816 |

All 15 mainland autonomous communities are represented, but coverage is uneven. Selection excludes the islands, Ceuta and Melilla using metadata labels and coordinate bounds; it is not an exact coastline-polygon filter.

![Data acquisition: metadata filtering, spatial selection, archive offsets, byte-range downloads, local caching](../presentation_assets/data_pipeline.png)

Instead of downloading complete archives, we locate selected JPEGs inside ZIP files and fetch their byte ranges. Each image is checked against its recorded size and CRC.

**Why this matters:** the mainland images are scattered across 98 training archives. Selective downloading makes the experiment practical on a laptop without downloading roughly 256 GB of complete archive data.

Source and revision: [OSV-5M dataset](https://huggingface.co/datasets/osv5m/osv5m), pinned revision `cff33609b56b54d8743b7ee7a416eb8433e9a681`. [Audit details](DATA_AUDIT.md).

---

## 03 · Sampling: broad coverage, then a controlled expansion

We began with **10,000 images**, spatially distributed across occupied **0.25° latitude/longitude cells**, with one image per capture sequence.

These cells spread the sample geographically. They are **not prediction classes or held-out spatial blocks**. A degree cell also has different physical dimensions at different latitudes.

The development corpus later grew to **30,000 images**:

| Role in expanded development corpus | Images |
|---|---:|
| Retained training references | 26,396 |
| Original development validation | 2,000 |
| Original pilot images excluded by the buffer | 1,604 |
| **Total** | **30,000** |

A further **1,000 images** were reserved separately for a later holdout comparison.

![Spatial distribution of original training references, expanded training references and reserved holdout](../results/data_expansion_v2/sampling_map.png)

**Sampling tradeoff:** the full mainland training source contains only 19,556 capture sequences. We cannot obtain 30,000 unique-sequence images. The expansion prefers new sequences, then permits up to four training images per sequence. Held-out sequences remain entirely outside training.

The middle and largest training sets both cover **12,580 distinct sequences**: the final 10,000 additions add views rather than new sequences. Image count and sequence diversity are therefore not fully isolated by this experiment.

---

## 04 · What counts as an honest comparison?

Nearby photos can make geolocation deceptively easy. We separate capture sequences and require a **1 km gap between retained training images and held-out queries**.

For the original pilot, an 80/20 allocation initially produced 8,000 candidate training images and 2,000 validation images. Buffering removed **1,604 training images**, leaving **6,396**.

![Original validation selection and one-kilometre training exclusion](../audit/trial_80_20_1km.png)

| Evaluation set | Purpose and history | Models evaluated |
|---|---|---|
| Development validation · 2,000 images | Reused to compare methods and tune settings | All development models |
| Official mainland test · 1,816 images | Initial locked comparison, before subsequent development | Original 6,396-reference hybrid and two retrieval references |
| Reserved holdout · 1,000 images | Reserved before expansion/soft-weighting evaluation; scored after models were fixed | Original hard, expanded hard, expanded soft |

**Controls:** learned scalers, geographic clusters and classifiers use training data only. Retrieval references contain training images only. Query coordinates enter evaluation, never prediction.

**What the controls do not establish:** a 1 km buffer does not guarantee independence of landscapes, photographers or visual content. Both test/holdout sets have now been viewed; future reuse must be acknowledged. We do not need a new holdout for every development experiment.

---

## 05 · How the system works now

![Implemented inference pipeline and the training artifacts it uses](../presentation_assets/current_pipeline.png)

1. **Represent the photo.** A frozen StreetCLIP image encoder produces a 768-dimensional vector—an embedding.
2. **Estimate broad location.** A trained classifier gives probabilities over 60 geographic clusters learned from training coordinates.
3. **Compare appearance.** Cosine similarity compares the query embedding with 26,396 cached training embeddings.
4. **Combine the clues softly.** More probable areas receive a ranking preference; other areas stay eligible.
5. **Choose coordinates.** Retrieve five candidates and return their inverse-cosine-distance-weighted geographic medoid.

**A medoid is an actual candidate location.** Here it is the retrieved point with the smallest weighted total geographic distance to the five candidates. This avoids averaging several distant plausible locations into an unrelated midpoint, but also restricts predictions to reference-image coordinates.

**Already implemented:** the feature extraction, area model, ranking, coordinate prediction, scoring and artifact verification. **Still needed:** a clean standalone prediction interface and the user-facing app.

---

## 06 · The experimental journey: representation mattered most

![Development median errors from the constant baseline through the current soft model; reference-set sizes are labelled](../presentation_assets/development_progress.png)

*Every bar uses the same 2,000 development-validation queries. The last two bars use more training references. Tuned settings were selected on this validation set; the chart is a development history, not an independent ranking of generalization performance.*

The central observation is that **ImageNet ResNet18 features were weak for this task, while the StreetCLIP representation was much more useful**.

The matched 1-neighbour comparison changes validation median error from **305.2 km with ResNet18** to **89.9 km with StreetCLIP**.

This changes architecture, model size, image resolution and pretraining together. We have established the benefit of the **representation package**, not isolated a single architectural cause.

---

## 07 · What the early neural and regression experiments taught us

| Experiment on original ResNet18 features | Validation median | What we learned |
|---|---:|---|
| Ridge, initial α=1 | 281.7 km | Direct linear coordinate regression is weak here |
| Ridge, selected α=1,000 | 277.4 km | Regularization tuning alone brings little improvement |
| Small MLP | 251.1 km | Nonlinearity helps, but training median is only 45.4 km: substantial overfitting |
| Frozen encoder + controlled linear head | 277.9 km | Reference arm for the fine-tuning comparison |
| Partially fine-tuned ResNet18 + same head | 255.4 km | About 8.1% lower median than the matched frozen arm; still weak local accuracy |

![Controlled ResNet18 training and validation learning curves](../results/resnet_comparison_v1/learning_curves.png)

We benchmarked training speed before running the comparison and kept shared initialization, head design and training schedule controlled. Partial fine-tuning updated layer4 convolutions while keeping batch-normalization statistics and affine parameters fixed.

**Conclusion:** neither a better coordinate head nor this conservative ResNet18 adaptation solved the problem. This justified investigating a stronger representation. It does **not** show that all fine-tuning strategies would fail.

---

## 08 · Retrieval is not automatically “take the closest image”

We tested **k = 1, 3, 5, 10, 20**, with three coordinate aggregation rules:

| Rule | Intuition | Risk |
|---|---|---|
| Uniform coordinate mean | Average candidate locations | Distant hypotheses can produce an implausible midpoint |
| Inverse-distance coordinate mean | Give stronger visual matches more influence | Can still blend incompatible locations |
| Inverse-distance geographic medoid | Pick a representative retrieved location | Can select the wrong geographic group |

On original StreetCLIP embeddings, **1-NN** achieved the lowest tested median (**89.9 km**), while a **10-neighbour weighted medoid** achieved the lowest tested mean (**163.6 km**).

**Established:** the best k depends on the objective and surrounding pipeline. We did not assume k=1 was universally best. The later hybrid selected k=5.

Mean error exposes distant failures; median describes a typical prediction. We report both, alongside within-25/50/100-km rates.

---

## 09 · Geographic classification helped—but hard exclusion had a cost

The first hybrid learned 30 or 60 geographic clusters from **training coordinates**, predicted likely clusters from image embeddings, then searched inside the top one or three predicted areas.

The selected configuration was **60 areas → top three → five-neighbour weighted medoid**. On the original 6,396 references, validation median improved from **89.9 to 58.9 km**.

![Comparison of hard geographic gates across the tested area counts and retrieval configurations](../results/hybrid_geolocation_v1/gate_comparison.png)

These geographic clusters are intermediate labels. The final target is still coordinates; we did not switch to H3 or use the sampling grid as prediction labels.

**The weakness:** if the area classifier is wrong, a hard gate can remove the correct region before retrieval gets a chance to use it.

---

## 10 · Diagnostics: are useful matches missing, or are we choosing badly?

![Candidate recall within 25 km, before and after the hard geographic gate](../presentation_assets/retrieval_diagnostic.png)

Using the original 6,396-reference model and development validation:

- A training reference is geographically close for almost every query: nearest-reference median **2.03 km**.
- The unrestricted top **20 visual neighbours** contain a reference within 25 km for **73.1%** of queries.
- Top **1** achieves only **31.7%** within 25 km.
- The hard top-three-area gate removes **every reference within 25 km for 29.4%** of queries that have one.

**Interpretation:** geographic coverage alone is not the whole problem. Ranking and deciding among visually plausible locations matter substantially.

**Important distinction:** the top-k curves use the query's true location to identify the best candidate. They are **oracle diagnostics of candidate potential**, not predictions the system can achieve without knowing the answer.

---

## 11 · More training data helped, with diminishing returns

We held the encoder, hybrid settings and validation queries fixed, then expanded the reference set.

![Learning curves for fixed hybrid and unrestricted retrieval as training references increase](../results/data_expansion_v2/learning_curve.png)

| Training references | Hard-hybrid median | Mean | Within 25 km |
|---:|---:|---:|---:|
| 6,396 | 58.9 km | 147.7 km | 32.2% |
| 16,396 | 49.2 km | 140.0 km | 36.4% |
| 26,396 | 44.1 km | 135.6 km | 39.6% |

**Established:** scaling improves this pipeline on the fixed development validation. The final increment still helps, although it adds views from existing sequences rather than new sequences.

**Not established:** that more images will keep improving at the same rate, or that the gains are solely due to broader geographic coverage. The area classifier and cluster model are refitted at each size, and sequence sampling changes with expansion.

---

## 12 · Soft weighting: geographic evidence should guide, not veto

The current ranking is:

```text
score(reference) = cosine_similarity(query, reference)
                 + λ × log(max(P(reference's area | query), 10⁻¹²))
```

All references remain eligible. The five highest-scoring references are aggregated using the **same original cosine-distance medoid weights**. We changed ranking, not the aggregation rule.

A fixed sweep tested **λ = 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2**; selection used validation median error.

![Soft-weighting sweep against the unchanged hard-filter baseline](../results/soft_weighting_v1/sweep.png)

| Expanded-reference approach | Validation median | Mean | Within 25 km |
|---|---:|---:|---:|
| No area preference, k=5 | 53.7 km | 150.8 km | 37.0% |
| Hard top-three-area filter | 44.1 km | 135.6 km | 39.6% |
| **Soft weighting, λ=0.005** | **37.4 km** | **124.1 km** | **42.1%** |

A light geographic preference works best in this sweep. Stronger weights make classifier errors more influential and worsen the measured results.

**Why 0.005 is meaningful:** it is not a 0.5% mixture weight. Probabilities of 0.5 and 0.001 incur penalties of approximately 0.0035 and 0.0345—a **0.031 cosine-score difference**. Probabilities are uncalibrated; λ depends on this particular score scale.

---

## 13 · Evaluation taught us to distinguish progress from generalization

Before expanding the data, we locked the original 6,396-reference hard hybrid and evaluated it on all 1,816 mainland official-test images.

| Original locked hybrid | Development validation | Official test |
|---|---:|---:|
| Median error | 58.9 km | 99.7 km |
| Mean error | 147.7 km | 169.0 km |

It still beat the fixed official-test references: unrestricted StreetCLIP 1-NN at **150.3 km median**, and k=10 medoid at **149.2 km median**.

**Established:** the original hybrid's advantage persisted on that test, but its validation result was optimistic relative to official-test performance.

All three methods worsened. Sample distribution, reference coverage and validation selection are plausible contributors; the measurements do not isolate their individual effects. Median nearest-reference distance was **3.74 km on official test**, versus **2.03 km on development validation**.

> The **99.7 km** official-test median belongs to the **original model**. We have not yet scored the expanded soft model on that benchmark. Its official-test result cannot be inferred from its development or later holdout score.

[Locked official-test report](../results/final_test_v1/README.md).

---

## 14 · Did the later improvements survive a reserved holdout?

We reserved 1,000 new-sequence images before the expansion experiment, kept them out of training, then fixed three models and the analysis before scoring.

![Fixed holdout comparison, with approximate 95-percent bootstrap intervals](../presentation_assets/holdout_comparison.png)

| Fixed model | Holdout median | Mean | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
| Original hard · 6,396 references | 52.1 km | 152.1 km | 35.0% | 61.0% |
| Expanded hard · 26,396 references | 27.8 km | 115.4 km | 47.9% | 71.4% |
| **Expanded soft · λ=0.005** | **21.2 km** | **103.7 km** | **53.5%** | **74.7%** |

**Both increments retain a benefit on this sample.** Soft weighting improves median by **6.7 km** over the expanded hard gate, with an approximate paired 95% bootstrap interval of **3.5–9.9 km improvement**. Its mean improves by **11.7 km**.

The soft-model median interval is approximately **17.8–24.7 km**. Its 90th-percentile improvement over expanded hard is uncertain: that paired interval crosses zero.

**Limits:** the holdout contains 235 Catalonia images, but only 2 Murcia and 4 Castilla-La Mancha images. It describes a selected, uneven sample—not population-representative Spain performance. Bootstrap intervals do not capture all spatial or photographer dependence. This set is now exposed, and no settings changed after scoring.

[Full fixed-model holdout report](../results/holdout_comparison_v1/README.md).

---

## 15 · A strong median still leaves a long failure tail

![Error distributions for all three models on the same holdout queries](../results/holdout_comparison_v1/error_cdf.png)

For the current soft model on the reserved holdout:

- Half the predictions are within approximately **21 km**.
- **53.5%** are within 25 km, **64.0%** within 50 km, and **74.7%** within 100 km.
- Mean error remains **103.7 km**.
- The 90th percentile is **384.5 km**: roughly one in ten predictions is farther off than this.

![Actual query photographs, their selected reference photographs and true-versus-predicted maps](../presentation_assets/qualitative_examples.png)

*Examples are selected deterministically near the 10th, 50th and 90th error percentiles, not hand-picked successes. Exact IDs, selected references and errors are recorded in [the example manifest](../presentation_assets/qualitative_examples.json). Grey map dots show source image locations, not a coastline.*

**What remains to investigate:** which scenes produce confident-looking but distant matches, whether errors concentrate by geography or photographer, and whether better feature ranking can separate these hypotheses. Similar-looking examples alone are not evidence of a particular causal failure mechanism.

---

## 16 · Why the workflow is practical on a Mac

The project runs locally on the **M4 Pro Mac with 24 GB unified memory**. Storage capacity is separate from RAM.

| Measured operation | Workload | Time |
|---|---|---:|
| Frozen ResNet18 extraction | 10,000 images | 29.4 seconds |
| Frozen StreetCLIP extraction | Original 10,000 images | 13 min 46 sec |
| Additional-image download | 20,000 training additions + 1,000 reserved images, 918 MB | 8 min 46 sec |
| Additional StreetCLIP extraction | 20,000 training additions | 27 min 4 sec |
| Reserved-holdout extraction | 1,000 images | 77.6 seconds |
| Seven-value soft-weighting sweep | Cached features, 2,000 validation queries | About 5.7 seconds |

StreetCLIP is slower because it uses a much larger vision model and 336-pixel inputs, versus ResNet18 at 224 pixels; architecture, capacity and preprocessing differ together.

**The key efficiency choice:** encode once, cache by image identity, then reuse features for classifiers, retrieval, ranking sweeps and evaluation. We do not rerun image extraction for each downstream idea.

These are measured batch/workload times, not a promise of single-photo app latency. The standalone prediction interface still needs a latency check.

---

## 17 · What the system will look like when ready

The final application wraps the already-tested model rather than inventing a new modeling pipeline.

```mermaid
flowchart LR
    A[Gallery image with known GPS] --> B[Browser shows photo]
    B --> C[Person places a map pin]
    A --> D[Local prediction service]
    E[Load fixed StreetCLIP + area model + cached references] --> D
    D --> F[Predicted GPS + reference image]
    C --> G[Reveal after guess]
    F --> G
    H[Ground-truth GPS: scoring only] --> G
    G --> I[Map: human / model / true location]
    I --> J[Compare human and model distance errors]
```

| Component | Status now | Ready-state behavior |
|---|---|---|
| Pinned encoder and preprocessing | Implemented and benchmarked | Load once; encode incoming photos consistently |
| Classifier, references and soft ranking | Implemented, saved and evaluated | Predict without retraining |
| Standalone prediction interface | Not yet packaged | One photo in → GPS, selected reference and timing out |
| Map/game UI | Planned | Photo → human pin → reveal locations and errors |
| Example gallery | Holdout/test images available; UI integration pending | Use images outside training references; label gallery evaluation history |
| Consolidated report | Notebook and experiment reports exist | Clear methods, comparisons, figures, caveats and reproduction guide |

Truth is needed to score a game round, but is not passed into the predictor. Using already-evaluated gallery images is fine for a demonstration; it does not create a new performance benchmark.

---

## 18 · What we plan to finish—and what is still only proposed

The current task has produced this preliminary presentation. The priorities below reflect the proposed next steps; experiments have not been run merely because they appear here.

| Priority | Work | Why / status |
|---|---|---|
| **Delivery** | Reusable prediction interface and timing | Package existing inference; not implemented as a clean interface yet |
| **Delivery** | Human-versus-model map demo | Turn the research pipeline into the intended experience |
| **Delivery** | Final report/presentation | Consolidate the completed study and distinguish all evaluation cohorts |
| **High-value check** | Current fixed model on cached official-test embeddings | Cheap common-benchmark follow-up; previously viewed test, no tuning from outcomes |
| **Focused analysis** | Inspect current-model failures | Identify the remaining ranking/generalization problem before more training |
| **Course-comparison proposal** | Downsampled pixels → PCA → ridge/kNN | Cheap non-CNN image-feature baseline; unfinished original item |
| **One bounded improvement proposal** | Learned embedding projection | Train a small mapping on cached features to improve geographic similarity; not run |
| **If budget permits** | Larger buffer or geographic-block robustness check | Test dependence on nearby reference coverage; not run |

**Defer for now:** more data beyond the current corpus, StreetCLIP fine-tuning, another encoder such as DINO, and a CNN trained from scratch unless the course rubric requires it.

**Set aside:** broad direct-coordinate loss sweeps and finer λ/k/cluster searches without a specific new hypothesis. Existing validation has already influenced many decisions.

No new holdout is required for every development tweak. A separately reserved evaluation is useful at a meaningful selection milestone; repeated use of any evaluation set must be described honestly.

The submission deadline and exact course rubric still need confirmation before assigning a schedule or declaring every requirement satisfied.

---

## 19 · What we can claim—and what we cannot yet claim

| Supported by the experiments | Not established |
|---|---|
| The image-to-coordinate pipeline is feasible locally | That it pinpoints addresses or works worldwide |
| StreetCLIP substantially outperforms the tested ResNet18 representation package here | That one architectural difference alone explains the gain |
| More references help the tested pipeline | That unlimited scaling will keep helping at the same rate |
| Soft area weighting improves over hard gating on development and this reserved holdout | That λ=0.005 is universal or globally optimal |
| Selected models reproduce their saved predictions; hashes and split checks pass | That a buffer removes every kind of spatial/photographer leakage |
| The current model achieves 21.2 km median on the specified reserved sample | That 21.2 km is population-representative accuracy across mainland Spain |
| The original hybrid achieves 99.7 km median on the official mainland test | That the expanded soft model has that official-test score |

StreetCLIP's external geotagged pretraining data are not fully available for overlap checks. Dataset split hygiene cannot resolve unknown external-pretraining overlap.

**Research outcome so far:** a progression from weak coordinate baselines to a useful retrieval-based system, with controlled follow-ups showing benefits from more data and softer geographic reasoning. **Remaining delivery outcome:** a reusable predictor, an interactive demonstration and a consolidated final report.

---

## Evidence and reproduction

The presentation reads existing artifacts; generating it does not train models, rescore a holdout or change predictions.

| Evidence | Location |
|---|---|
| Current results and saved notebook outputs | [main.ipynb](../main.ipynb) |
| Durable decisions, experiment history and remaining work | [PLAN.md](PLAN.md) |
| Initial scope | [VISION.md](VISION.md) |
| Data availability and selective-download audit | [DATA_AUDIT.md](DATA_AUDIT.md) |
| Initial baselines | [Baseline report](../results/baselines_v1/README.md) |
| Ridge/MLP comparisons | [Embedding-model report](../results/embedding_comparison_v1/README.md) |
| Controlled ResNet18 comparison | [Fine-tuning report](../results/resnet_comparison_v1/README.md) |
| Representation comparison | [StreetCLIP report](../results/streetclip_v1/README.md) |
| Geographic hard gating | [Hybrid report](../results/hybrid_geolocation_v1/README.md) |
| Data-size experiment | [Expansion report](../results/data_expansion_v2/README.md) |
| Soft-weighting sweep | [Soft-weighting report](../results/soft_weighting_v1/README.md) |
| Original locked official-test evaluation | [Official-test report](../results/final_test_v1/README.md) |
| Fixed reserved-holdout evaluation | [Holdout report](../results/holdout_comparison_v1/README.md) |
| New presentation-figure source records | [figure_sources.json](../presentation_assets/figure_sources.json) |

New presentation figures are built by [build_preliminary_presentation_assets.py](../scripts/build_preliminary_presentation_assets.py), using saved metrics and already-downloaded images. Query/reference photographs in the examples come from OSV-5M; source IDs and exact selections are retained. The demo storyboard is explicitly illustrative. Existing experiment figures remain in their original result folders.

**Presentation checklist:** every number identifies its evaluation context; every planned feature is labelled; current model settings and reference count are explicit; large-error and coverage limitations remain visible.
