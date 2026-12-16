"""Record saved soft-weighting results in the notebook and durable plan."""
import json
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'results/soft_weighting_v1';m=json.loads((D/'metrics.json').read_text());best=m['selected_by_median'];hard=m['hard_baseline'];path=ROOT/'main.ipynb';nb=nbformat.read(path,4)
if any(c.cell_type=='markdown' and c.source.startswith('### Soft geographic weighting') for c in nb.cells):raise FileExistsError('Notebook section already recorded')
s=nb.cells[0].source
s=s.replace('|\n\n| Data expansion','|\n| Data expansion')
idx=s.index('\n\n**Current finding:**')
s=s[:idx]+f"\n| Soft weighting · development only | λ={best['lambda']}; median {best['median_km']:.1f} km / mean {best['mean_km']:.1f} km | {best['within_25_km']:.1%} within 25 km; seven-value validation sweep; fresh holdout unscored |"+s[idx:]
start=s.index('**Current finding:**');end=s.index('\n\n',start)
s=s[:start]+f'''**Current finding:** soft area weighting improves expanded-set development median/mean from {hard['median_km']:.1f}/{hard['mean_km']:.1f} km with a hard gate to **{best['median_km']:.1f}/{best['mean_km']:.1f} km**, selecting λ={best['lambda']} from seven values. These are reused-validation results, not a new test score. The earlier locked 6,396-reference model retains its official-test result of 99.7/169.0 km; the fresh holdout remains unscored. External encoder pretraining overlap remains unknown.'''+s[end:]
start=s.index('**Next step:**');end=s.index('\n\n',start)
s=s[:start]+'''**Next step:** freeze the selected soft-weighting candidate and a holdout comparison protocol, then evaluate against the fixed hard gate on the reserved 1,000-image holdout before further tuning. Account for the holdout's uneven geography. Preserve the earlier official-test evaluation.'''+s[end:]
s+='\n[Soft geographic weighting report](results/soft_weighting_v1/README.md)\n';nb.cells[0].source=s
register=next(c for c in nb.cells if c.cell_type=='markdown' and c.source.startswith('### Experiment register'))
register.source=register.source.replace('\n\nFitted models:',f"\n| Soft geographic weighting | Complete, development only | Seven λ values; selected {best['lambda']}; median/mean {best['median_km']:.1f}/{best['mean_km']:.1f} km |\n\nFitted models:")
cells=[nbformat.v4.new_markdown_cell('''### Soft geographic weighting — 11 December 2026

Reuse the expanded **26,396 training references**, pinned StreetCLIP embeddings and saved **60-area classifier**. Original **2,000-image development validation** stays unchanged. No download, image encoding, classifier refit or calibration.

Replace the hard top-three-area filter with:

`score = cosine_similarity + λ × log(max(P(reference_area | query), 1e-12))`

All references remain eligible. Select the five highest-scoring references, then use the same geographic medoid weighted by **original cosine distance**; the soft score changes ranking only. This isolates soft ranking from a change in aggregation.

Predeclare λ ∈ **{0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2}** and choose minimum validation median error, first candidate on exact ties. λ=0 is an unrestricted **k=5** medoid control, distinct from earlier k=1/k=10 baselines. Reproduce the hard-gate predictions before comparing.

**Scale:** λ=0.005 is not a 0.5% mixture weight. Probabilities of 0.5 and 0.001 incur penalties of approximately 0.0035 and 0.0345, a 0.031 cosine-score difference. Area probabilities are uncalibrated; λ is specific to this formula.'''),nbformat.v4.new_code_cell('''soft_weighting = json.loads((PROJECT / "results/soft_weighting_v1/metrics.json").read_text())
soft_verification = json.loads((PROJECT / "results/soft_weighting_v1/verification.json").read_text())
assert soft_verification["passed"] and not soft_verification["fresh_holdout_scored"]
soft_rows = [("Hard top-3 gate", soft_weighting["hard_baseline"])] + [(f"Soft λ={s['lambda']}", s) for s in soft_weighting["scores"]]
table(["Method", "Median km", "Mean km", "90th percentile km", "Within25km", "Within50km", "Within100km"], [
    [label, f"{s['median_km']:.1f}", f"{s['mean_km']:.1f}", f"{s['p90_km']:.1f}",
     f"{s['within_25_km']:.1%}", f"{s['within_50_km']:.1%}", f"{s['within_100_km']:.1%}"]
    for label, s in soft_rows
])
display(Image(filename=str(PROJECT / "results/soft_weighting_v1/sweep.png"), width=1200))'''),nbformat.v4.new_markdown_cell(f'''**Outcome:** selected **λ={best['lambda']}**, with **{best['median_km']:.1f} km median / {best['mean_km']:.1f} km mean**, compared with the reproduced hard gate at **{hard['median_km']:.1f}/{hard['mean_km']:.1f} km**. Median error improves {(1-best['median_km']/hard['median_km']):.1%}; mean error improves {(1-best['mean_km']/hard['mean_km']):.1%}. Within 25 km rises from {hard['within_25_km']:.1%} to {best['within_25_km']:.1%}; within 100 km reaches {best['within_100_km']:.1%}.

A light area preference beats both no preference (λ=0) and hard exclusion on this development sample. Stronger weights worsen results. For 17.3% of queries, the selected candidate includes at least one neighbour outside the old hard gate; this describes changed candidate sets, not a causal attribution of all gains. No finer λ search was run after seeing scores.

**Verification and limits:** all candidate metrics recompute; 70 sampled ranking/medoid checks pass; hard-gate predictions reproduce exactly; classifier hash stays unchanged. Seven-way selection on repeatedly reused validation can be optimistic. The reserved **1,000-image holdout remains unencoded and unscored**, and official test was not rescored. Repeated training sequences, uneven holdout geography and unknown external encoder pretraining overlap remain limitations.

Next recommendation: freeze the selected soft candidate and evaluation protocol, then compare with the hard gate on the reserved holdout before further tuning.

Artifacts: [report](results/soft_weighting_v1/README.md), protocol, full metrics, all candidate predictions/neighbours, area probabilities, independent verification and `data/models/soft_weighting_v1.joblib`. Notebook Run All remains read-only.''')]
ix=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 7.'));nb.cells[ix:ix]=cells
nb.cells[-1].source+='\n- [x] Sweep soft area weighting on expanded references; preserve all seven candidates, hard-gate control and verification. Fresh holdout remains unscored.\n'
nbformat.validate(nb);nbformat.write(nb,path)
p=ROOT/'docs/PLAN.md';s=p.read_text();start=s.index('**Current position:**');end=s.index('\n\n',start)
s=s[:start]+f'''**Current position:** soft geographic weighting on 26,396 training references improves development median/mean to **{best['median_km']:.1f}/{best['mean_km']:.1f} km** (λ={best['lambda']}, selected from seven), versus {hard['median_km']:.1f}/{hard['mean_km']:.1f} km with the hard top-three-area filter. Same 2,000-image validation, classifier, embeddings and k=5 cosine-weighted geographic medoid. Fresh 1,000-sequence holdout remains unscored. Earlier locked 6,396-reference model and official-test scores remain unchanged: 99.7/169.0 km.'''+s[end:]
start=s.index('**Next step:**');end=s.index('\n\n',start)
s=s[:start]+'''**Next step:** freeze the selected soft candidate and a fresh-holdout comparison protocol, then compare with the fixed hard gate on the reserved 1,000-image holdout before further tuning. Its geography is uneven; interpret it as this selected sample, not a population-representative Spain estimate. Do not reuse the official test for new model selection.'''+s[end:]
s+='''\n\n## Soft geographic weighting v1 — complete (development only)\n\n- [x] Predeclare λ values 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 before scoring.\n- [x] Reuse saved expanded 60-area model and embeddings; change neighbour ranking only.\n- [x] Score every training reference by cosine similarity + λ log(max(area probability, 1e-12)); keep k=5 and medoid weights based on original cosine distances.\n- [x] Reproduce all hard-gate predictions; λ=0 supplies matched unrestricted k=5 control.\n- [x] Save all candidate predictions/neighbours, selected package, report and verification.\n- [x] Update and execute read-only results notebook.\n- [ ] Freeze a new evaluation protocol and score reserved holdout before further tuning (not performed in this experiment).\n\n| Method / λ | Median km | Mean km | Within 25 km | Within 100 km |\n|---|---:|---:|---:|---:|\n'''
for label,r in [('Hard top-3',hard)]+[(str(r['lambda']),r) for r in m['scores']]:s+=f"| {label} | {r['median_km']:.1f} | {r['mean_km']:.1f} | {r['within_25_km']:.1%} | {r['within_100_km']:.1%} |\n"
s+=f'''\nSelected λ={best['lambda']}: median improves {(1-best['median_km']/hard['median_km']):.1%}, mean improves {(1-best['mean_km']/hard['mean_km']):.1%} versus the hard gate. A small coefficient is meaningful on the log-probability scale: probabilities 0.5 vs 0.001 differ by about 0.031 cosine-score units at λ=0.005. Stronger weights worsen validation results; no follow-up fine grid was run.\n\nChecks: all candidate metrics recomputed; 70 independent sampled ranking/medoid checks passed; hard predictions reproduced; saved area model hash unchanged. Fresh holdout remains unencoded/unscored; official test was not rescored. These are seven-way selection results on reused validation and need a fresh check. Reference sampling and external-pretraining limitations remain.\n\nArtifacts: [soft-weighting report](results/soft_weighting_v1/README.md), `results/soft_weighting_v1/`, `data/models/soft_weighting_v1.joblib`. Scripts: `soft_weighting_v1.py`, `report_soft_weighting_v1.py`, `update_notebook_soft_weighting_v1.py`.\n'''
p.write_text(s);print('Recorded soft weighting in notebook and PLAN.')
