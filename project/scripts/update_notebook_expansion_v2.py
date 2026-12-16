import nbformat,json
from pathlib import Path
root=Path('project');path=root/'main.ipynb';nb=nbformat.read(path,4)
D=root/'results/data_expansion_v2';m=json.loads((D/'metrics.json').read_text());ex=json.loads((D/'extraction.json').read_text());download=json.loads((D/'download_full.json').read_text())
large=next(s for s in m['scores'] if s['training_images']==26396 and s['method']=='hybrid')
s=nb.cells[0].source
start=s.index('**Next step:**');end=s.index('\n\n',start)
s=s[:start]+'''**Next step:** use development results and retrieval diagnostics to choose the next experiment (soft area weighting or learned feature ranking). A fresh 1,000-sequence holdout is reserved and remains unscored. The earlier official-test model and scores are preserved.'''+s[end:]
anchor='\n**Current finding:**';idx=s.index(anchor)
s=s[:idx]+f"\n| Data expansion · development only | 26,396 training references; fixed hybrid median {large['median_km']:.1f} km / mean {large['mean_km']:.1f} km | Original 2,000-image validation; fresh 1,000-image holdout unscored |\n"+s[idx:]
s+='\n[Data expansion and retrieval diagnostics](results/data_expansion_v2/README.md)\n';nb.cells[0].source=s
cells=[nbformat.v4.new_markdown_cell('''### Retrieval diagnosis and 30k development corpus — 11 December 2026

This follow-up preserves the locked official-test model and scores. All comparisons below use the original **2,000-image development validation**. A new **1,000-image, sequence-disjoint holdout** was reserved before download and remains unscored.

**Oracle diagnostics:** use the true validation location to find the geographically closest member among visual candidates. This measures candidate potential, not achievable prediction accuracy. Within 25 km: unrestricted top1 contains a suitable reference for31.65% of queries, top20 for73.05%, top100 for90.35%. The top-three-area gate removes every within25km reference for29.41% of queries that have one. Geographic coverage alone is already good (nearest training reference median2.03km); visual ranking and choice of candidate are substantial bottlenecks.'''),nbformat.v4.new_code_cell('''retrieval_diagnosis = json.loads((PROJECT / "results/retrieval_diagnostics_v2/metrics.json").read_text())
table(["Candidates", "Unrestricted oracle median km", "Unrestricted oracle within25km", "Area-gated oracle within25km"], [
    [k, f"{retrieval_diagnosis['retrieval']['unrestricted'][str(k)]['median_km']:.1f}",
     f"{retrieval_diagnosis['retrieval']['unrestricted'][str(k)]['within_25_km']:.1%}",
     f"{retrieval_diagnosis['retrieval']['top3_area_gate'][str(k)]['within_25_km']:.1%}"]
    for k in (1, 5, 20, 50, 100)
])'''),nbformat.v4.new_markdown_cell('''**Controlled data-size comparison:** geographically distributed20,000 training additions expand the development corpus from10,000 to30,000 images. Retained training references grow6,396→16,396→26,396; original validation and excluded pilot rows stay out of training. Training references remain at least1km from both original validation and fresh holdout, with entire heldout sequences excluded.

There are only19,556 mainland source sequences, so30k images cannot retain the original one-image-per-sequence rule. Prefer new sequences, then permit up to4 training images per sequence (a cap of3 fell800 additions short after exclusions). Larger sets therefore change image count and within-sequence diversity together. Both16,396 and26,396 training sets cover12,580 sequences; the final10k additions are extra views. The fresh holdout has only2 Murcia and4 Castilla-La Mancha images versus235 Catalonia images; interpret aggregate results as specific to this selected sample, without strong region-level claims.

The encoder, preprocessing and hybrid settings stay fixed. Refit train-only60 geographic clusters and the C=1 logistic area classifier at each expanded size, then top3 areas/k5 weighted medoid. Compare against fixed unrestricted1NN and k10medoid. At the original size, reuse the saved model and reproduce its previous score. No official-test rescoring or fresh-holdout scoring.'''),nbformat.v4.new_code_cell('''expansion = json.loads((PROJECT / "results/data_expansion_v2/metrics.json").read_text())
expansion_verification = json.loads((PROJECT / "results/data_expansion_v2/verification.json").read_text())
assert expansion_verification["passed"] and not expansion_verification["fresh_holdout_scored"]
table(["Training references", "Method", "Median km", "Mean km", "Within25km", "Within100km"], [
    [f"{s['training_images']:,}", s['method'], f"{s['median_km']:.1f}", f"{s['mean_km']:.1f}",
     f"{s['within_25_km']:.1%}", f"{s['within_100_km']:.1%}"] for s in expansion["scores"]
])
display(Image(filename=str(PROJECT / "results/data_expansion_v2/learning_curve.png"), width=1200))'''),nbformat.v4.new_markdown_cell(f'''**Preparation and limits:** download21,000 images (20k additions plus1k reserved holdout) in{download['elapsed_seconds']:.1f}s, {download['downloaded_jpeg_bytes']/1e6:.1f}MB new JPEGs, no failures. Extract20,000 additional training embeddings in{ex['elapsed_seconds']:.1f}s ({20000/ex['elapsed_seconds']:.2f}images/s), with the same pinned StreetCLIP vision encoder.

At26,396 references the unchanged hybrid obtains **{large['median_km']:.1f}km median /{large['mean_km']:.1f}km mean** on development validation. This is not a new independent test result. Compare all sizes/methods above before deciding the next development change; do not infer fresh-holdout performance. External pretraining overlap remains unknown.

Artifacts: [report](results/data_expansion_v2/README.md), frozen protocol/manifests, download/extraction records, all validation predictions, area diagnostics and independent verification. Notebook Run All remains read-only.''')]
ix=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 7.'))
nb.cells[ix:ix]=cells
nb.cells[-1].source=nb.cells[-1].source.replace('- [ ] Choose the next experiment from the representation/data/formulation evidence.','- [x] Run validation retrieval diagnostics and the nested30k development-corpus comparison; reserve a fresh unscored holdout.')
register = next(c for c in nb.cells if c.cell_type == 'markdown' and c.source.startswith('### Experiment register'))
register.source = register.source.replace("\n\nFitted models:", f"\n| Retrieval diagnosis / data expansion | Complete, development only | 26,396 training references; fixed hybrid {large['median_km']:.1f}/{large['mean_km']:.1f} km median/mean; fresh holdout unscored |\n\nFitted models:")
nbformat.validate(nb);nbformat.write(nb,path)
p=root/'docs/PLAN.md';s=p.read_text();start=s.index('**Next step');end=s.index('\n\n',start)
s=s[:start]+f'''**Next step:** use the completed retrieval diagnostics and data-size comparison to choose the next development experiment (soft geographic weighting or learned feature ranking). The fixed hybrid at26,396 references has development median/mean **{large['median_km']:.1f}/{large['mean_km']:.1f}km**. Fresh1,000-sequence holdout remains unscored; existing official-test evaluation is preserved.'''+s[end:]
s=s.replace('## Data expansion v2 — in progress','## Data expansion v2 — complete (development comparison)')
for phrase in ['Download21,000 additional/holdout images with checksums.','Extract20,000 additional training StreetCLIP features with pinned settings.','Compare6,396 /16,396 /26,396 training references on original2,000 validation images: fixed K60/top3/k5medoid and fixed1NN/k10medoid references.','Verify and add results to notebook.']:s=s.replace('- [ ] '+phrase,'- [x] '+phrase)
s+='\nFresh holdout region counts are uneven (Murcia2, Castilla-La Mancha4, Catalonia235/1,000); aggregate scores describe this selected sample, not population-representative Spain performance. Both larger training sets contain12,580 unique sequences, so the final10k additions add views rather than new sequences.\n\n### Expansion outcomes (development only)\n\n| References | Method | Median km | Mean km | Within100km |\n|---:|---|---:|---:|---:|\n'
for r in m['scores']:s+=f"| {r['training_images']:,} | {r['method']} | {r['median_km']:.1f} | {r['mean_km']:.1f} | {r['within_100_km']:.1%} |\n"
s+=f"\nDownload: {download['elapsed_seconds']:.1f}s, {download['downloaded_jpeg_bytes']/1e6:.1f}MB, no failures. Additional StreetCLIP extraction: {ex['elapsed_seconds']:.1f}s. Verification passed; original-size hybrid score reproduced. Fresh holdout and official test were not scored. Report: [data expansion v2](results/data_expansion_v2/README.md).\n"
p.write_text(s)
print('Notebook and PLAN updated with expansion results.')
