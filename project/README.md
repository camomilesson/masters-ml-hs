# GeoGuessr AI — visual geolocation in mainland Spain

Predict a street photo's WGS84 coordinates from its pixels, then let a classroom compete against the model in a live map-pin game. The project follows experiments from ResNet baselines and coordinate regression to StreetCLIP retrieval with geographic weighting.

**[Live game](https://donde-game.vercel.app/)** · **[How it works](https://donde-game.vercel.app/how-it-works)** · **[Research notebook](main.ipynb)** · **[Presentation guide](docs/PRESENTATION_GUIDE.md)**

## Final results

The frozen final model, `full_expansion_v1`, uses **58,491 training references**. Its final evaluation covers all **1,816 photos in our mainland-Spain OSV-5M official-test subset**.

| Metric | Final soft model | Original hard-gate model |
|---|---:|---:|
| Median error | **44.7 km** | 99.7 km |
| Mean error | **116.8 km** | 169.0 km |
| P90 error | **333.6 km** | 440.6 km |
| Within 25 km | **36.23%** | 20.76% |
| Within 50 km | **52.59%** | 35.24% |
| Within 100 km | **66.13%** | 50.06% |

Both columns use the **same test photos**. The original model had 6,396 references, so this compares complete pipelines with different reference coverage. It does not isolate the effect of soft weighting. The final-minus-original median difference is −54.9 km, with an approximate paired capture-sequence bootstrap 95% interval of [−68.7, −43.5] km.

The final model's median on the separate, repeatedly reused 2,000-photo development set is **36.5 km**. That is a development result, not an interchangeable test score.

[Full test report](results/full_model_test_v1/README.md) · [Metrics and regional results](results/full_model_test_v1/metrics.json) · [Per-photo predictions](results/full_model_test_v1/predictions.csv)

![Final and original model test-error distributions and final error locations](results/full_model_test_v1/test_comparison.png)

## How the predictor works

```mermaid
flowchart LR
    A[Query photo] --> B[Frozen StreetCLIP encoder]
    B --> C[768 image features]
    C --> D[Area classifier: 60 probabilities]
    C --> E[Cosine similarity to training references]
    D --> F[Soft geographic ranking]
    E --> F
    F --> G[Top five references]
    G --> H[Weighted geographic medoid]
    H --> I[Predicted coordinates]
```

During training, KMeans groups **training locations** into 60 geographic areas. A StandardScaler and multinomial logistic-regression classifier learn to predict these area labels from image features. StreetCLIP remains frozen; we store the reference embeddings, area labels and coordinates.

At inference, every reference is ranked by:

```text
cosine_similarity + 0.005 × log(max(P(reference_area | query), 1e-12))
```

All references remain eligible. The five highest-ranked references are weighted by their original inverse cosine distances. The geographic medoid selects the reference location with the smallest weighted sum of distances to those five locations. The prediction is an actual training-reference location, not an average of coordinates or necessarily the first match.

Only query pixels enter prediction. Query GPS metadata, the true location and human guesses are not model inputs. [Predictor interface and implementation checks](docs/PREDICTOR.md).

## Experiment history and limitations

The [notebook](main.ipynb) documents constant-location, ResNet nearest-neighbour, ridge, MLP, partial ResNet fine-tuning, StreetCLIP retrieval, geographic gating, soft ranking and reference-set expansion experiments. The largest gains came from changing the visual representation and adding geographic guidance. Later data expansion produced smaller gains.

- Training excludes evaluation-photo IDs and capture sequences, with at least a 1 km geographic buffer. This measures performance without a nearby reference; the medoid cannot predict within that buffer because it returns a reference location.
- Development validation was reused for model selection. Spatial cross-validation was not run.
- The official test was previously evaluated for an earlier model, and a few photos were used in live demos. The final model was frozen before its full test evaluation, with no fitting or tuning during that run; this is **not a pristine untouched test set**. The reserved holdout has also already been inspected.
- Geographic coverage is uneven. Results do not estimate population-representative accuracy across Spain; sequence-bootstrap intervals do not capture all spatial dependence.
- StreetCLIP's street-image pretraining dataset is unreleased, so overlap cannot be independently ruled out. Its comparison with ResNet changes architecture, capacity, resolution and pretraining together. [StreetCLIP model card](https://huggingface.co/geolocal/StreetCLIP).
- The predictor assumes mainland-Spain input and has no out-of-scope detector. Large errors remain, as the mean and P90 show.

## Classroom game

Each game draws **three random official-test photos**, without repetition and avoiding the preceding game's photos. Students join through a QR code, enter names, enlarge the photo if needed, place map pins and submit. The host starts and reveals rounds on the projector. Reveals show ranked errors, player/model/true-location pins, and the model's five retrieved reference photos and locations. The host can finish early after any reveal.

- **Vercel:** Next.js player interface, host view and authenticated game API.
- **Supabase:** shared game state and private retrieved-reference previews.
- **Laptop:** an outbound Python worker runs the frozen model live, using an available GPU or CPU.

The game is a demonstration of model behaviour and human guesses. Three rounds do not replace the full evaluation. [Game setup, deployment and controls](game/README.md).

## Run locally

All commands below run from the **repository root**. Use Python 3.11 and Node.js/npm compatible with the bundled Next.js version.

```sh
python3.11 -m venv project/.venv
project/.venv/bin/python -m pip install -r project/requirements-lock.txt
npm ci --prefix project/game
```

### Read the research

Open [main.ipynb](main.ipynb) in Jupyter or a notebook editor using the project Python environment. Saved outputs and reports can be inspected without downloading the dataset. Run All reads existing artifacts; it does not train models or score new images. Executing all cells requires the corresponding local artifacts.

### Prepare inference artifacts

A fresh Git clone **does not contain** the fitted Python models, full reference images, embeddings or cached StreetCLIP checkpoint. These are large local artifacts ignored by Git. Public game query photos and research figures are included.

For the default predictor, restore the original artifact layout under `project/`, including:

- `data/models/full_expansion_v1.joblib`
- `data/embeddings/full_expansion_v1_streetclip.npy`
- Reference JPEGs under `data/images/train/`
- The pinned StreetCLIP checkpoint under `.cache/huggingface/hub/`

Keep the tracked protocols, manifests and encoder provenance files in place: the predictor checks hashes and row alignment. For reconstruction rather than restoring an existing artifact set, consult the [data audit](docs/DATA_AUDIT.md), [experiment plan](docs/PLAN.md) and [full-expansion report](results/full_expansion_v1/README.md); the scripts document the staged download, extraction and fitting process. Installing dependencies alone does not recreate these artifacts.

With artifacts available:

```sh
project/.venv/bin/python project/predictor.py /path/to/street_photo.jpg --device auto
```

### Start the game and worker

On a fresh checkout, copy the example configuration and replace its placeholder passwords/secrets:

```sh
cp project/game/.env.example project/game/.env.local
npm run dev --prefix project/game
```

In another terminal:

```sh
project/.venv/bin/python -u project/scripts/game_worker.py --device auto
```

Open [localhost:3000/host](http://localhost:3000/host) and sign in with your configured `HOST_PASSWORD`. Use separate browser profiles/private sessions for test players at `/play`. Local memory state disappears when the server restarts. A localhost QR is not reachable from students' phones; use a reachable LAN address or the hosted deployment for that.

Production uses Vercel with Root Directory `project/game`, Supabase, and server-side environment variables. The laptop worker needs the game URL and matching worker secret. See the [game deployment instructions](game/README.md#deployment) and [.env.example](game/.env.example). Keep real environment files private.

## Verification and reproduction

With dependencies installed:

```sh
npm test --prefix project/game
npm run typecheck --prefix project/game
npm run build --prefix project/game
```

With local model artifacts restored:

```sh
project/.venv/bin/python project/scripts/verify_predictor.py
project/.venv/bin/python project/scripts/report_full_model_test.py
```

The first command checks predictor equivalence against saved development outputs. The second regenerates the final report and figure from saved test predictions without fitting or scoring. The [final evaluation script](scripts/evaluate_full_model_test.py) refuses to overwrite completed results. The [game README](game/README.md#checks) covers browser rehearsals, which reset the selected game and require the live model.

## Repository guide

| Path | Contents |
|---|---|
| [main.ipynb](main.ipynb) | Research narrative, experiment progression and saved outputs |
| [predictor.py](predictor.py), [PREDICTOR.md](docs/PREDICTOR.md) | Final inference implementation and interface |
| [results/](results/) | Versioned experiment reports, metrics, predictions and protocols |
| [audit/](audit/) | Data selection, split manifests and separation audits |
| [docs/](docs/README.md) | Supporting guides, data audit and historical planning notes |
| [scripts/](scripts/) | Data preparation, training, evaluation, verification and reporting |
| [game/](game/) | Next.js game, Supabase migration and presentation companion |
| [PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md) | Model explanation, presentation flow and likely questions |
| [requirements-lock.txt](requirements-lock.txt) | Pinned Python environment |

Data source: [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m). Visual encoder: [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP). Maps: [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Consult the respective providers for data/model usage terms.
