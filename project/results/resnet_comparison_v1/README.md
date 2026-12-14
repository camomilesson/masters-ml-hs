# Frozen versus partially fine-tuned ResNet18

Measured 11 December 2026 on the M4 Pro / 24 GB unified-memory Mac. Use unchanged split v1: 6,396 retained training, 2,000 validation, 1,604 excluded. Official test data is never loaded.

## Controlled design

Both arms use ImageNet ResNet18, the same fixed train-only embedding standardization and Linear(512,2) coordinate head, the same AEQD target representation/scale, deterministic official image preprocessing, MSE, batch size, shuffle order and stopping rule. No augmentation. All batch-normalization statistics AND affine parameters remain frozen.

A fixed five-epoch common head warmup (AdamW lr=0.001) initializes both arms with identical weights. AdamW states reset at the fork. Then train the head at lr=0.0001; the partial arm also trains layer4 convolutions at lr=0.00001. Weight decay=0.0001. Maximum 20 comparison epochs; patience=5; select the minimum validation median error, allowing the warmup endpoint as epoch 0. One seed (20261211), one run per arm; no further hyperparameter sweep.

Although layer4 is the final stage, it contains most of ResNet18's weights: about 8.39 million trainable parameters in the partial arm versus 1,026 in the frozen arm. It remains a high-capacity experiment.

## Full-image training-speed benchmark

Actual JPEG decode/preprocessing → encoder → head → backward → AdamW update on MPS. Two warmup steps excluded; zero loader subprocesses. Benchmark weights are discarded before the comparison. Short runs have timing noise and exclude validation, model loading and caching.

| Mode | Batch | Measured images | Seconds | Images/sec | Projected training pass (6,396 images) |
|---|---:|---:|---:|---:|---:|
| frozen | 32 | 448 | 1.415 | 316.6 | 20.2 sec |
| frozen | 64 | 384 | 1.188 | 323.2 | 19.8 sec |
| partial | 32 | 448 | 1.512 | 296.4 | 21.6 sec |
| partial | 64 | 384 | 1.232 | 311.8 | 20.5 sec |

Batch **64** was selected using partial-training throughput, before looking at comparison scores.

## Exact frozen-prefix caching and actual run times

No image augmentation or prefix/batch-normalization updates occur, so outputs through layer3 can be reused exactly. Cache float32 activations for the 8,396 eligible train/validation images. The frozen control equivalently uses the existing pooled embeddings. The partial arm runs trainable layer4 on cached prefix activations; gradients still update layer4 convolutions and the head. This avoids repeatedly decoding and executing the fixed prefix. It is not a full-image training-speed measurement.

The prefix cache occupies 1.685 GB and took 27.31 seconds including decode, preprocessing, prefix execution, pooled-feature equivalence checks, CPU copy and array flush (model loading and final checksum excluded). Pooled features agree with the original embedding cache to maximum absolute difference **0.0**. Common head warmup took 0.63 seconds, excluding loading/setup.

| Arm | Epochs after warmup | Selected epoch | Cached optimization sec | Per-epoch evaluation sec | Arm wall sec |
|---|---:|---:|---:|---:|---:|
| frozen | 10 | 5 | 0.79 | 0.04 | 0.92 |
| partial | 11 | 6 | 43.76 | 17.41 | 61.32 |

Arm wall time includes its comparison loop, checkpoint copying and progress writes; final prediction export/model serialization are outside it. Times are not matched compute budgets. Cached optimization speeds must not be interpreted as image-to-model throughput.

## Selected-checkpoint results

| Arm | Train median km | Validation median km | Validation mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 262.2 | 277.9 | 292.2 | 0.80% | 2.25% | 8.15% |
| partial | 166.6 | 255.4 | 277.8 | 0.80% | 3.25% | 11.75% |

Partial fine-tuning changes validation median error by **8.1% lower** relative to the paired frozen control. The earlier cached-feature MLP reached 251.1 km validation median; compare it as context, not a head-matched ablation.

![Learning curves](learning_curves.png)

![Validation error maps](error_maps.png)

These are validation-selected development results, with no multiple-seed confidence estimates or official-test evaluation. A single paired run cannot establish a universally best architecture or training schedule. The metric-coordinate squared-error objective can still average ambiguous locations; fine-tuning does not remove that limitation.

## Integrity and artifacts

- `config.json`: predeclared comparison policy; `training_benchmark.json`: actual-image speed measurements.
- `prefix_cache_summary.json`: cache timing, shape, checksum and feature equivalence.
- `metrics.json`: common warmup, all epochs, selection, parameters, timings and provenance.
- `frozen/predictions.csv`, `partial/predictions.csv`: aligned training/validation predictions and errors.
- `verification.json`: split isolation, metric checks, parameter/BN invariants and raw-image checkpoint verification.
- `../../data/models/resnet_comparison_v1_{warmup,frozen,partial}.pt`: common start and selected full-image-capable models.
- `../../data/activations/resnet18_layer3_split_v1.npy`: reusable frozen-prefix cache and adjacent row/provenance metadata.

The initial execution was stopped after a per-epoch timer-variable error was found. The separate benchmark/cache were unaffected. That preliminary execution is archived under `instrumentation_attempt1/` and is not included in selected results; the corrected run uses unchanged declared settings.

## Reproduction

```sh
project/.venv/bin/python project/scripts/benchmark_resnet_training.py
project/.venv/bin/python project/scripts/cache_resnet_prefix.py
project/.venv/bin/python project/scripts/train_resnet_comparison.py
project/.venv/bin/python project/scripts/report_resnet_comparison.py
```

The training script refuses to overwrite completed comparison metrics. Use a new version for follow-ups. The report script reads saved results and performs a small raw-image inference check; notebook Run All only displays existing artifacts.

Sources: [PyTorch transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), [BatchNorm2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html), [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html).
