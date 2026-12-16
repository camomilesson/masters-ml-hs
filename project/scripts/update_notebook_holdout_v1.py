"""Record completed fixed-model holdout comparison and preserve historical results."""
import json
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'results/holdout_comparison_v1';m=json.loads((D/'metrics.json').read_text());v=json.loads((D/'verification.json').read_text());assert v['passed']
soft=m['scores']['expanded_soft'];hard=m['scores']['expanded_hard'];orig=m['scores']['original_hard'];pair=m['paired_comparisons']['expanded_soft_minus_expanded_hard'];ci=pair['median_km']['bootstrap_95_percent_interval'];ex=json.loads((D/'extraction.json').read_text());path=ROOT/'main.ipynb';nb=nbformat.read(path,4)
if any(c.cell_type=='markdown' and c.source.startswith('### Reserved-holdout comparison') for c in nb.cells):raise FileExistsError('Holdout section already recorded')
s=nb.cells[0].source
start=s.index('**Current status');end=s.index('\n\n',start)
s=s[:start]+'''**Current status — 11 December 2026:** the expanded soft-weighting model (λ=0.005, 26,396 training references) has now been checked on the reserved 1,000-image holdout against two fixed hard-filter models. No model or parameter changed after holdout scoring. The earlier official-test evaluation remains a separate result for the original 6,396-reference model.'''+s[end:]
s=s.replace('Original 2,000-image validation; fresh 1,000-image holdout unscored','Original 2,000-image development validation').replace('seven-value validation sweep; fresh holdout unscored','seven-value development-validation sweep')
idx=s.index('\n\n**Current finding:**')
s=s[:idx]+f"\n| **Reserved holdout · expanded soft** | **{soft['median_km']:.1f} km median / {soft['mean_km']:.1f} km mean** | {soft['within_25_km']:.1%} within 25 km; {soft['within_100_km']:.1%} within 100 km; n=1,000; uneven geography |"+s[idx:]
start=s.index('**Current finding:**');end=s.index('\n\n',start)
s=s[:start]+f'''**Current finding:** both improvements carried over to this reserved sample. Holdout median/mean: original hard gate **{orig['median_km']:.1f}/{orig['mean_km']:.1f} km**, expanded hard gate **{hard['median_km']:.1f}/{hard['mean_km']:.1f} km**, expanded soft weighting **{soft['median_km']:.1f}/{soft['mean_km']:.1f} km**. Paired soft-minus-expanded-hard median difference is {pair['median_km']['difference']:.1f} km (approximate 95% bootstrap interval {ci[0]:.1f} to {ci[1]:.1f} km). Uneven holdout geography and residual dependence limit generalization; this is not a population-representative Spain estimate. The mean and tail still show large misses. External encoder pretraining overlap remains unknown.'''+s[end:]
start=s.index('**Next step:**');end=s.index('\n\n',start)
s=s[:start]+'''**Next step:** build the map demo and course report around the fixed expanded soft model, preserving development, reserved-holdout and earlier official-test results as separate evaluations. The holdout is now exposed; further reuse must be acknowledged. No automatic retuning from these outcomes.'''+s[end:]
s+='\n[Reserved-holdout comparison report](results/holdout_comparison_v1/README.md)\n';nb.cells[0].source=s
register=next(c for c in nb.cells if c.cell_type=='markdown' and c.source.startswith('### Experiment register'))
register.source=register.source.replace('\n\nFitted models:',f"\n| Fixed reserved-holdout comparison | Complete | Original hard / expanded hard / expanded soft: {orig['median_km']:.1f} / {hard['median_km']:.1f} / {soft['median_km']:.1f} km median on same 1,000 queries; no refit or selection |\n\nFitted models:")
cells=[nbformat.v4.new_markdown_cell('''### Reserved-holdout comparison — 11 December 2026

**Freeze before scoring:** compare the original 6,396-reference hard top-three-area gate, expanded 26,396-reference hard gate and expanded soft ranking at **λ=0.005**. All use 60 training-only geographic clusters and a five-neighbour medoid weighted by original inverse cosine distances. No classifier, reference, parameter or aggregation changes. The selected candidate is the existing expanded soft model; these scores do not select a new winner.

**Same queries:** all 1,000 reserved images, one per previously unused capture sequence. No training ID/sequence overlap; minimum expanded-training separation **1.000017 km**. All JPEG size/CRC checks pass. Images are encoded with the same pinned StreetCLIP vision encoder and preprocessing. Reproduce all 2,000 prior validation predictions for each model before any holdout predictions.

**Predeclared analysis:** median error is the primary comparison; also mean, 90th percentile and accuracy within 25/50/100 km. Use 2,000 paired sequence-bootstrap resamples, seed 20261211, for approximate 95% percentile intervals and paired differences. Since all sequences are unique, this equals paired image bootstrap; it does not capture all spatial or photographer dependence.'''),nbformat.v4.new_code_cell('''holdout_comparison = json.loads((PROJECT / "results/holdout_comparison_v1/metrics.json").read_text())
holdout_verification = json.loads((PROJECT / "results/holdout_comparison_v1/verification.json").read_text())
assert holdout_verification["passed"] and not holdout_comparison["official_test_rescored"]
holdout_labels = {"original_hard": "Original hard · 6,396", "expanded_hard": "Expanded hard · 26,396", "expanded_soft": "Expanded soft λ=0.005 · 26,396"}
table(["Fixed approach", "Median km", "Mean km", "P90 km", "Within25km", "Within50km", "Within100km"], [
    [holdout_labels[name], f"{s['median_km']:.1f}", f"{s['mean_km']:.1f}", f"{s['p90_km']:.1f}",
     f"{s['within_25_km']:.1%}", f"{s['within_50_km']:.1%}", f"{s['within_100_km']:.1%}"]
    for name, s in holdout_comparison["scores"].items()
])
table(["Model", "Development median / mean km", "Holdout median / mean km"], [
    [holdout_labels[name], f"{dev['median_km']:.1f} / {dev['mean_km']:.1f}",
     f"{holdout_comparison['scores'][name]['median_km']:.1f} / {holdout_comparison['scores'][name]['mean_km']:.1f}"]
    for name, dev in [("original_hard", hybrid["selected_by_median"]), ("expanded_hard", soft_weighting["hard_baseline"]), ("expanded_soft", soft_weighting["selected_by_median"])]
])'''),nbformat.v4.new_code_cell('''paired_holdout_rows = []
for comparison, entries in holdout_comparison["paired_comparisons"].items():
    for key in ("median_km", "mean_km", "p90_km", "within_25_km", "within_100_km"):
        item = entries[key]
        factor = 100 if key.startswith("within") else 1
        lo, hi = item["bootstrap_95_percent_interval"]
        paired_holdout_rows.append([comparison.replace("_", " "), key + (" (pp)" if factor == 100 else ""),
                                   f"{item['difference'] * factor:+.1f}", f"[{lo * factor:+.1f}, {hi * factor:+.1f}]"])
table(["Paired comparison", "Metric", "Difference", "Approximate 95% interval"], paired_holdout_rows)
soft_holdout_intervals = holdout_comparison["bootstrap_95_percent_intervals"]["expanded_soft"]
table(["Soft-model metric", "Approximate 95% interval"], [
    [key, f"[{lo:.1f}, {hi:.1f}] km" if key.endswith("_km") and not key.startswith("within") else f"[{lo:.1%}, {hi:.1%}]"]
    for key, (lo, hi) in soft_holdout_intervals.items()
])
display(Image(filename=str(PROJECT / "results/holdout_comparison_v1/error_cdf.png"), width=1100))
display(Image(filename=str(PROJECT / "results/holdout_comparison_v1/error_maps.png"), width=1200))'''),nbformat.v4.new_markdown_cell(f'''**Interpretation:** more training data and soft weighting both retain their benefit on this previously reserved sample. Soft weighting improves median by **{-pair['median_km']['difference']:.1f} km** versus the expanded hard gate, with a paired approximate 95% interval of **{-ci[1]:.1f}–{-ci[0]:.1f} km improvement**. Its mean improves by **{-pair['mean_km']['difference']:.1f} km**. The soft model's P90 improvement has an interval crossing zero, so the extreme-tail gain is uncertain. At **{soft['mean_km']:.1f} km mean** and **{soft['p90_km']:.1f} km P90**, distant mistakes remain.

**Coverage limits:** this holdout comes from unused official-training sequences, not an independent collection or the official test. Reservation required a 1 km gap from every existing pilot image, leaving uneven coverage: **235 Catalonia, 2 Murcia and 4 Castilla-La Mancha images**. Absolute scores describe this selected sample, not population-representative Spain accuracy. Paired comparisons are more useful than equating absolute scores across development, this holdout and official test. Very small regional groups do not support reliable conclusions.

The earlier **99.7/169.0 km official-test result belongs to the original 6,396-reference model**, not the expanded soft model. External encoder pretraining overlap remains unknown. **This holdout is now exposed**; no model was changed after scoring and no official-test rescore occurred.

**Preparation and verification:** 1,000 frozen embeddings in {ex['elapsed_seconds']:.1f} seconds; all 3,000 predictions/metrics and confidence intervals checked; sampled bootstrap draws and independent great-circle distances agree; model hashes stay unchanged. Original official-test model and feature cache hashes also stay unchanged.

Next recommendation: keep this fixed expanded soft model for the demo/report. Preserve all three evaluation contexts and limitations. Notebook Run All remains read-only.

Artifacts: [holdout report](results/holdout_comparison_v1/README.md), locked protocol, manifest, geometry/CRC audit, encoder record, development reproduction, metrics, all predictions, bootstrap metrics, verification and plots.'''),nbformat.v4.new_code_cell('''holdout_regions = holdout_comparison["regional_scores"]["expanded_soft"]
table(["Holdout region", "n", "Soft median km", "Soft mean km", "Within25km", "Small group"], [
    [region, r["images"], f"{r['median_km']:.1f}", f"{r['mean_km']:.1f}", f"{r['within_25_km']:.1%}", "n < 20; descriptive only" if r["images"] < 20 else ""]
    for region, r in holdout_regions.items()
])''')]
ix=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 7.'));nb.cells[ix:ix]=cells
nb.cells[-1].source+='\n- [x] Freeze and evaluate three models on the reserved 1,000-image holdout; record paired uncertainty, coverage limits and unchanged model hashes. Holdout now exposed.\n';nbformat.validate(nb);nbformat.write(nb,path)
p=ROOT/'docs/PLAN.md';s=p.read_text();start=s.index('**Current position:**');end=s.index('\n\n',start)
s=s[:start]+f'''**Current position:** completed the fixed three-model comparison on the previously reserved 1,000-image holdout. Median/mean: original hard **{orig['median_km']:.1f}/{orig['mean_km']:.1f} km**, expanded hard **{hard['median_km']:.1f}/{hard['mean_km']:.1f} km**, expanded soft λ=0.005 **{soft['median_km']:.1f}/{soft['mean_km']:.1f} km**. Soft is {soft['within_25_km']:.1%} within 25 km and {soft['within_100_km']:.1%} within 100 km. No model refit, retuning or selection from outcomes. Holdout is now exposed; uneven geography limits generalization. Development soft score remains 37.4/124.1 km. Earlier original-model official test remains 99.7/169.0 km; not rescored.'''+s[end:]
start=s.index('**Next step:**');end=s.index('\n\n',start)
s=s[:start]+'''**Next step:** build the small map demo and prepare the course report using the fixed expanded soft model. Preserve development, reserved-holdout and earlier official-test results as separate evaluations with their model/reference identities. No automatic tuning from the holdout; future reuse must be acknowledged.'''+s[end:]
s=s.replace('- [ ] Select subsequent development experiment before scoring fresh holdout. Official test is not reused as unseen evaluation.','- [x] Select soft weighting on development validation, then freeze and score reserved holdout in holdout_comparison_v1; official test not reused.')
s=s.replace('- [ ] Freeze a new evaluation protocol and score reserved holdout before further tuning (not performed in this experiment).','- [x] Freeze a new evaluation protocol and score reserved holdout in the subsequent holdout_comparison_v1 experiment.')
s+='''\n\n## Reserved-holdout comparison v1 — complete\n\n- [x] Freeze three models and paired analysis before scoring; preserve hashes and λ=0.005.\n- [x] Verify all 1,000 JPEG checksums/sizes; no training ID/sequence overlap; >=1km separation.\n- [x] Encode reserved images with same pinned StreetCLIP; reproduce all development predictions for all three models before holdout inference.\n- [x] Score the same 1,000 images for all models without refit or retuning.\n- [x] Compute paired 2,000-resample bootstrap intervals; save all predictions and bootstrap metrics.\n- [x] Independently verify metrics, selected references, intervals and sampled distances/draws; check original official-test model/cache unchanged.\n- [x] Update and execute the read-only notebook.\n\n| Fixed model | Holdout median km | Mean km | P90 km | Within25km | Within100km |\n|---|---:|---:|---:|---:|---:|\n'''
for name,label in [('original_hard','Original hard · 6,396'),('expanded_hard','Expanded hard · 26,396'),('expanded_soft','Expanded soft λ=0.005 · 26,396')]:
 r=m['scores'][name];s+=f"| {label} | {r['median_km']:.1f} | {r['mean_km']:.1f} | {r['p90_km']:.1f} | {r['within_25_km']:.1%} | {r['within_100_km']:.1%} |\n"
s+=f'''\nSoft minus expanded-hard median: **{pair['median_km']['difference']:+.1f} km**, approximate paired 95% bootstrap interval **[{ci[0]:+.1f}, {ci[1]:+.1f}] km**; mean difference {pair['mean_km']['difference']:+.1f} km. Both data expansion and soft ranking benefits persist on this sample. Soft-model P90 improvement remains uncertain (interval crosses zero).\n\nHoldout geography is uneven (Catalonia235, Murcia2, Castilla-La Mancha4); scores describe this selected sample, not population-representative Spain. Capture-sequence bootstrap does not capture all spatial/photographer dependence. Minimum expanded-training gap1.000017km, no shared sequences or IDs. Encoder pretraining overlap remains unknown. The previously reserved holdout is now exposed; no model change followed scoring. The older original-model official test99.7/169.0km must not be attributed to the expanded soft model.\n\nExtraction: {ex['elapsed_seconds']:.1f}s for1,000 images. All3,000 predictions and metrics verified; model hashes unchanged. Original official-test model and feature cache unchanged.\n\nArtifacts: [reserved-holdout report](results/holdout_comparison_v1/README.md), `results/holdout_comparison_v1/`, `data/embeddings/holdout_v1_streetclip.npy` and IDs. Scripts: `lock_holdout_v1.py`, `extract_holdout_v1.py`, `evaluate_holdout_v1.py`, `report_holdout_v1.py`, `update_notebook_holdout_v1.py`.\n'''
p.write_text(s);print('Recorded holdout comparison in notebook and PLAN.')
