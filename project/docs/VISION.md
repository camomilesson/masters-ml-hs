# Vision: mainland Spain visual geolocation

Agreed 11 December 2026. This records the starting scope; changes should be explicit. See [PLAN.md](PLAN.md) for current progress, subsequent decisions and remaining work.

## Goal
Predict geographic coordinates from a single street-level photo known to come from mainland Spain. Compare classical image features, pretrained CNN representations, and, time permitting, CNN training or fine-tuning. Produce a measured ML study and a small human-versus-model map demo.

## Data and scope
Use OSV-5M, subject to a coverage and download feasibility audit. Exclude the Balearic and Canary Islands, Ceuta and Melilla. Catalunya can serve as a development subset. The exact sample size follows coverage, storage and throughput measurements.

Only image pixels enter the predictor. Coordinates are labels; administrative, creator, sequence and environmental metadata are for auditing, splitting or analysis, not prediction inputs. Preserve image IDs and provenance.

## Prediction and experiments
Coordinates are the primary output. Start with a constant-location baseline, nearest-neighbor retrieval on frozen CNN embeddings, and ridge regression on those embeddings. Use a suitable metric coordinate system for regression, converting predictions back to latitude/longitude.

Next compare a small MLP and a downsampled-pixel/PCA baseline. Fine-tune a lightweight CNN and compare with the same architecture trained from scratch if time allows. CLIP/DINO and hybrid methods are stretch work.

Retrieval is an alternative coordinate predictor, not contingent on regression working. Regions or H3 are fallback formulations if coordinate methods prove inadequate on validation data.

## Evaluation
Preserve the official test split for final evaluation. Create spatially separated validation data from the official training split. Fit PCA, scalers and other learned preprocessing on training data only. Tune models, losses and any fallback formulation using validation data.

Primary measures: median and mean geographic distance error, plus fractions within fixed distance thresholds. Compare all models on the same examples. Inspect error maps, regional imbalance and dense versus sparse coverage. Record runtime and compute requirements.

## Implementation approach
Develop locally, benchmark before considering rented compute, and keep code portable across devices. Cache frozen embeddings by image ID, encoder and preprocessing version. Use conservative training augmentation and deterministic evaluation preprocessing.

The first milestone is an end-to-end loop: photo → CNN embedding → coordinate prediction → distance evaluation. Build the map demo after the first evaluated model.

## Open decisions
- Mainland Spain coverage and feasible selective download method.
- Dataset size and spatial validation design.
- CNN architecture, projected coordinate system and training loss.
- Current submission deadline and available experiment budget.

## Sources
- https://osv5m.github.io/
- https://huggingface.co/datasets/osv5m/osv5m
