# 10,000-image pilot: download and embedding benchmark

Measured on 11 December 2026.

## Pilot selection

- 10,000 official-training images; all 15 mainland autonomous communities.
- Fixed seed 20261211; round-robin across occupied 0.25-degree latitude/longitude cells.
- One image per capture sequence; processing order shuffled deterministically.
- Selected 756 of 764 occupied source cells. Eight were lost to the global unique-sequence constraint. These cells are approximately 21–28 km across, not equal-area partitions.
- This is a geographically spread development sample, not a population-weighted random sample or a validation split. Nearby roads and shared creators can still occur.
- JPEG payload: 425,151,813 bytes (425.2 MB decimal).
- Official test images were not added to the pilot.

![Coverage](../audit/pilot_coverage.png)

## Download speed

The main run used 12 concurrent workers and completed in **259.4 seconds**. It downloaded 9,879 images and checksum-validated 121 already cached images. Zero unrecovered failures. There were 0 retry events.

Measured new-image throughput: **38.1 images/second**, or **1.62 MB/second of JPEG payload**. This includes URL resolution, network waits, retries, checksum checks and disk writes. Wire-response bodies totaled 430.6 MB across 9,977 HTTP requests; protocol headers and TLS traffic are not included.

A preceding 120-image cold-start check took 6.95 seconds (17.3 images/second). The cold-start and main runs total 266.3 seconds, with a small amount of data pre-existing from the audit. Prior metadata and ZIP-index scans, dependency installation, and model download are excluded. Download performance depends on this connection and server conditions; it is not raw line speed.

## Mac and encoder

- Apple M4 Pro, 14 CPU cores (10 performance / 4 efficiency), 24 GB unified memory.
- Python 3.11.15; PyTorch 2.15.0; torchvision 0.29.2.
- Apple MPS GPU acceleration available; float32 ResNet18, ImageNet IMAGENET1K_V1 weights, final classifier replaced by identity.
- Official preprocessing: resize shorter side to 256, center crop 224×224, ImageNet normalization; no augmentation.
- Six PyTorch CPU threads. Three synthetic warmup batches precede each timed run.

## Embedding extraction speed

| Device | Batch | Loader workers | Images | Seconds | Images/sec |
|---|---:|---:|---:|---:|---:|
| CPU calibration | 32 | 0 | 512 | 8.87 | 57.7 |
| MPS calibration | 16 | 0 | 512 | 1.55 | 330.7 |
| MPS calibration | 32 | 0 | 512 | 1.54 | 332.5 |
| MPS calibration | 64 | 0 | 512 | 1.54 | 332.8 |
| MPS calibration | 32 | 4 | 512 | 22.46 | 22.8 |
| MPS calibration | 64 | 4 | 512 | 22.28 | 23.0 |
| **MPS full pilot** | **64** | **0** | **10,000** | **29.40** | **340.1** |

Extraction timing includes JPEG decode, preprocessing, loading, forward passes, GPU synchronization and copying features back to CPU. It excludes model loading, weight download and synthetic warmup. Filesystem caches are warm from downloading and calibration; this is a local development throughput measurement. Calibration ran while downloading, so its CPU comparison is indicative rather than an isolated hardware benchmark.

Writing the embedding array and aligned coordinate/ID table took another 0.017 seconds. Features occupy 20.48 MB: 10,000 × 512 float32 values.

Four loader subprocesses were slower on the 512-image calibration because startup/teardown is included. This does not establish that workers are always worse for longer or heavier workloads. The best observed configuration was used for the full pilot.

## Integrity and artifacts

All requested images were CRC/size-verified on download or cache reuse. Full extraction decoded all 10,000 JPEGs successfully. The embedding cache has the expected shape, finite values, nonzero rows and IDs in exactly manifest order. No model was trained and no geolocation accuracy was measured.

- `audit/pilot_manifest.csv`: frozen selected IDs, coordinates, sequence IDs, archive members and checksums.
- `audit/pilot_selection.json`: selection counts and parameters.
- `audit/download_{warmup,full}.json`: measured download runs.
- `audit/embedding_calibration.json`: CPU/MPS and batch/loader comparison.
- `audit/embedding_extraction.json`: full-pilot extraction results.
- `audit/dataset_provenance.json`: observed Hugging Face dataset revision.
- `data/images/train/<id>.jpg`: local JPEGs (ignored by Git).
- `data/embeddings/pilot_resnet18_imagenet1k_v1.npy`: cached features (ignored by Git).
- `data/embeddings/pilot_ids.csv`: aligned IDs and coordinates.

## Reproduce

```sh
uv venv project/.venv --python 3.11
UV_CACHE_DIR=project/.cache/uv uv pip install --python project/.venv/bin/python -r project/xrequirements-lock.txt
project/.venv/bin/python project/scripts/download_pilot.py --workers 12 --tag full
project/.venv/bin/python project/scripts/benchmark_embeddings.py --mode calibrate
project/.venv/bin/python project/scripts/benchmark_embeddings.py --mode extract
project/.venv/bin/python project/scripts/report_pilot.py
```

Rerunning the downloader reuses checksum-valid files, so a warm-cache run does not reproduce network throughput. The frozen manifest is sufficient to download this pilot; selecting a new one requires the metadata/manifests from the audit.

## Interpretation

This Mac comfortably supports the frozen-CNN feature-extraction stage at the measured pilot scale. There is no evidence here requiring rented compute for that stage. Training/fine-tuning and larger encoders still need their own measurements. Next, establish spatial/sequence-separated validation and fit constant-location, nearest-neighbor and ridge baselines.

Sources: [ResNet18 weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [OSV-5M files](https://huggingface.co/datasets/osv5m/osv5m/tree/main).
