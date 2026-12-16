# Using the geolocation predictor

`predictor.py` packages the measured soft-weighting pipeline for inference. It loads existing artifacts, fits nothing and downloads nothing. The default model is `full_expansion_v1` (58,491 references); `soft_weighting_v1` selects the previous 26,396-reference model. Both retain their original settings and evaluation identities.

From the repository root, using `project/.venv`:

```python
from project.predictor import GeoPredictor

predictor = GeoPredictor()  # keep one instance alive for the demo
result = predictor.predict("/path/to/street_photo.jpg")
print(result["latitude"], result["longitude"])
print(result["matches"])
```

A Pillow `Image` is also accepted. `predict_many([path_or_image, ...])` returns results in input order. `encode([...])` returns pinned StreetCLIP embeddings, and `predict_embeddings(array)` accepts those embeddings for cache reuse or reproducibility checks. Only image pixels enter image inference; EXIF GPS and filenames are not prediction inputs. RGB conversion and preprocessing match the experiments, including not applying EXIF rotation. Images are assumed to come from mainland Spain; there is no out-of-scope detector.

For a command-line prediction:

```sh
project/.venv/bin/python project/predictor.py /path/to/photo.jpg
```

Optional flags: `--model soft_weighting_v1` and `--device cpu|mps|cuda|auto`. Auto selects an available accelerator, then CPU. The model and references load once at construction; the image encoder loads on the first image call. The local pinned checkpoint must already exist in `project/.cache/huggingface/hub`. Environments without GPU access can use CPU; accelerator access may require running outside a restricted sandbox. Input files are not changed.

## Result contract

Each prediction is a JSON-safe dictionary:

- `latitude`, `longitude`: predicted WGS84 coordinates.
- `selected_reference_id`: training photo whose location is returned by the medoid.
- `matches`: five references ordered by soft ranking, each with `rank`, `reference_id`, coordinates, local `image_path`, `cosine_similarity`, `ranking_score`, `area_probability`, `aggregation_weight` and `selected`.
- `model`, `model_sha256`, `reference_count`, `encoder_revision`: exact inference identity.
- `elapsed_seconds`: included by the single-image `predict` method; includes encoder loading on a cold call. This is measured latency, not a fixed performance guarantee.

Ranking score is `cosine_similarity + 0.005 * log(max(area_probability, 1e-12))`. Aggregation weights use original inverse cosine distances, not ranking scores. The selected medoid need not be the first match. Scores and area probabilities are not calibrated location confidence estimates. True query coordinates and human guesses belong in the demo's scoring layer, outside this interface.

References, manifests, protocol hashes and embeddings are checked at load time. Keep their row order unchanged. Model weights, images and embeddings remain ignored by Git and must be present locally; copying the Python file alone does not copy the model.

## Verification

```sh
project/.venv/bin/python project/scripts/verify_predictor.py
project/.venv/bin/python project/scripts/verify_predictor.py --images --device mps
```

Saved checks in `results/predictor_v1/verification.json` reproduce all 2,000 development coordinate predictions and all five neighbour IDs for each supported model (4,000 predictions total). They also check single-query consistency, invalid features, 16 raw-photo predictions, Pillow/path agreement and JSON serialization. These are implementation-equivalence checks, not new performance estimates. No holdout or official-test images are scored.
