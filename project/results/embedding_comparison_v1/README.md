# Ridge sweep and small embedding MLP

Measured 11 December 2026 on the existing frozen ResNet18 embeddings and unchanged split v1 (6,396 train / 2,000 validation). Excluded images never enter fitting. Official test data is not loaded.

## Predeclared experiments

- Ridge alphas: 0.01, 0.1, 1, 10, 100, 1,000, 10,000, 100,000. Train-only StandardScaler; fixed AEQD coordinate targets. Select the smallest validation median distance error.
- One MLP: 512 → 256 → 64 → 2, ReLU, dropout 0.1 after each hidden activation. AdamW, lr=0.001, weight decay=0.0001, batch=128. Maximum 200 epochs, patience=25. Seed=20261211; one run.
- MLP input scaler and target center/scale use retained training only. Both target axes share a single RMS training coordinate standard deviation, preserving isotropic projected squared error up to a constant factor. Select the checkpoint with lowest validation median geographic error.
- All geographic scores use haversine after inverse projection, just as the original baselines. No clipping/snap-to-road. Validation is used for model selection here; results are tuned development estimates, not final test performance.

## Comparison

| Model | Train median km | Validation median km | Validation mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
| Original ridge alpha=1 | 253.9 | 281.7 | 297.5 | 0.35% | 1.75% | 7.95% |
| Selected ridge alpha=1000 | 263.4 | 277.4 | 291.0 | 0.55% | 2.10% | 8.05% |
| MLP selected checkpoint | 45.4 | 251.1 | 277.8 | 1.40% | 3.95% | 13.50% |

Ridge sweep: 0.26 seconds for fitting/evaluating the eight candidates (artifact loading/writes excluded). MLP: 147,906 parameters, device mps, 112 epochs, selected epoch 87, 9.14 seconds of training and per-epoch evaluation (setup/loading excluded).

## Interpretation

Regularization improves ridge median validation error only about 1.5% relative to alpha=1, suggesting its initial alpha was not the main limitation. The nonlinear head improves median validation error about 9.5% relative to selected ridge, but has a large train/validation gap: about 45 km versus 251 km. It fits the training set much better than it generalizes. This supports a generalization limitation for this MLP; it does not isolate whether sample size, features, regularization or task ambiguity is the primary cause.

MLP close-localization performance remains weak (1.4% within 25 km), below the original 1-NN reference (15.1%). Different predictors still trade coarse average accuracy against occasional close matches. Do not equate lower median error with success on every metric.

![Regularization and learning curves](diagnostics.png)

![Validation error maps](error_maps.png)

The learning curve shows continuing training gains without comparable validation gains. Scores shown in the table are from the best selected checkpoint, not the last epoch. Only one seeded run and one spatial validation split were used. MPS execution is not guaranteed bitwise reproducible.

## Artifacts

- `../ridge_sweep_v1/config.json`, `metrics.json`: declared grid, every alpha's train/validation scores, selected alpha, timings and provenance.
- `../mlp_v1/config.json`, `metrics.json`: declared architecture/training settings, full epoch history, chosen checkpoint and scores.
- `../ridge_sweep_v1/predictions.csv`, `../mlp_v1/predictions.csv`: aligned train and validation predictions; excluded images absent.
- `../../data/models/ridge_sweep_v1.joblib`, `../../data/models/mlp_v1.pt`: selected fitted models and train-only preprocessing.
- `verification.json`: split/hash alignment, training-only scaler checks, metric recomputation, independent distance checks and saved-model reproduction.

## Reproduction

```sh
project/.venv/bin/python project/scripts/ridge_sweep.py
project/.venv/bin/python project/scripts/train_embedding_mlp.py
project/.venv/bin/python project/scripts/report_embedding_models.py
```

Training scripts refuse to overwrite a completed run directory. Preserve these runs and use a new version for follow-up experiments. The report script reads saved results and regenerates comparison outputs without training. Notebook Run All remains read-only.

Proposed next work: compare stronger regularization or a smaller nonlinear head, and train geography-adapted CNN features using a controlled frozen-versus-fine-tuned comparison. Additional training data needs a validation-safe selection with the same held-out locations and buffer/sequence rules. No further experiment is run by this report.
