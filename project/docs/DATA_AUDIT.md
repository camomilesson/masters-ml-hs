# OSV-5M mainland Spain data audit

Audited 11 December 2026 using complete official metadata and all 103 ZIP central directories.

## Coverage

| Region | Train | Test |
|---|---:|---:|
| Andalusia | 12,370 | 366 |
| Aragon | 4,212 | 83 |
| Asturias | 2,560 | 51 |
| Basque Country | 4,043 | 31 |
| Cantabria | 2,941 | 38 |
| Castille and Leon | 14,684 | 245 |
| Castille-La Mancha | 2,527 | 214 |
| Catalonia | 14,955 | 202 |
| Extremadura | 3,938 | 40 |
| Galicia | 8,620 | 227 |
| La Rioja | 893 | 12 |
| Madrid | 7,105 | 36 |
| Murcia | 1,270 | 64 |
| Navarre | 2,167 | 19 |
| Valencia | 7,380 | 188 |
| **Total** | **89,665** | **1,816** |

All selected IDs occur in the corresponding ZIP indexes, exactly once. Catalunya is a viable development subset (14,955 train / 202 test). Counts describe availability, not balanced coverage. Training images occupy 244 half-degree geographic bins; test images occupy 201. These are descriptive bins, not model targets.

## Selection rule and limitations

Country ES, exclude Balearic Islands, Canary Islands, Ceuta and Melilla by region; require latitude 35.9–43.85 and longitude −9.6–3.4. Bounds alone include some Balearic images, so region exclusions are necessary. One test row labeled Andalusia/Tarifa is at 35.88125, −5.50624 (south of mainland Spain) and was excluded. This operational filter is not a coastline polygon; coastal/islet and coordinate-label anomalies deserve further inspection before freezing the final dataset.

## Split audit

No shared image IDs or capture-sequence IDs between selected train and test. Within each split, sequences repeat: 19,556 unique sequences in train and 1,141 in test. This corrects the earlier assumption that every dataset image has a unique sequence. There are 134 shared creator usernames. Group validation by sequence as well as spatial location; inspect creator effects. The claimed 1 km spatial separation has not yet been independently verified.

## Download feasibility

The dataset contains 98 training and 5 test ZIP archives. Mainland images are spread across all of them. Whole-archive downloads would transfer 246.37 GB train + 9.43 GB test (decimal GB).

HTTP Range works. Read each ZIP central directory, match JPEG filename IDs to metadata, then fetch the local entry header and exact JPEG byte range. These selected entries use ZIP method 0 (stored), so JPEG bytes equal member sizes. Verify uncompressed length and ZIP CRC before atomic save. No full ZIP extraction or archive-sized local storage is needed.

- Training JPEGs: 3,826,482,224 bytes (3.83 GB).
- Test JPEGs: 70,687,519 bytes (70.7 MB).
- Combined JPEGs: 3.90 GB decimal / 3.63 GiB.
- One-time ZIP-index traffic: 477,664,718 bytes (~478 MB).
- Full metadata scan: 3,031,766,636 bytes (~3.03 GB), streamed; only Spanish rows saved.

Three test JPEGs and three training JPEGs were retrieved and CRC-verified. This validates selective access, not all-image decoding. About 183,000 HTTP range requests would be needed by the simple two-request-per-image implementation for the full selection; latency may dominate. Use bounded concurrency, retries, resumability and a timed pilot before downloading everything. The included downloader is a sequential proof of concept with a default limit of three, not a fully optimized bulk downloader.

## Reproducible artifacts

- `scripts/audit_osv5m.py`: stream metadata; keep Spanish and mainland CSVs.
- `scripts/audit_zip.py`: cache remote ZIP indexes.
- `scripts/summarize_audit.py`: produce coverage counts and per-image download manifests.
- `scripts/download_images.py --split train --limit 3`: fetch a small verified sample.
- `audit/coverage.json`: machine-readable results.
- `data/metadata/{train,test}_download.csv`: exact member offsets, sizes and checksums.

## Next step

Start with a spatially distributed 5,000–10,000-image training pilot and build spatial/sequence-separated validation. Download the full training selection only after timing the downloader and encoder. Preserve the official test selection for final evaluation. Do not select the pilot by CSV order or archive number; that could bias geographic coverage.

## Sources

- https://huggingface.co/datasets/osv5m/osv5m/tree/main
- https://huggingface.co/datasets/osv5m/osv5m/tree/main/images/train
- https://huggingface.co/datasets/osv5m/osv5m/tree/main/images/test
- https://osv5m.github.io/
