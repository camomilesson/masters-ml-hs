"""Render the saved final-model test evaluation; never score or fit a model."""
import os,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=ROOT/'results/full_model_test_v1'
r=json.loads((D/'metrics.json').read_text());s=r['scores'];old=r['original_hard_gate_scores']
with (D/'predictions.csv').open() as f: rows=list(csv.DictReader(f))
with (ROOT/'results/final_test_v1/predictions.csv').open() as f: prior=[x for x in csv.DictReader(f) if x['method']=='locked_hybrid']
assert [x['id'] for x in rows]==[x['id'] for x in prior]
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for records,label,color in [(prior,'Original hard gate · 6,396 refs','#707d78'),(rows,'Final soft model · 58,491 refs','#ef6b35')]:
 e=np.sort([float(x['error_km']) for x in records]);axes[0].plot(e,np.arange(1,len(e)+1)/len(e),label=label,color=color)
axes[0].set(xlabel='Geographic error (km)',ylabel='Fraction of test photos',xlim=(0,600),ylim=(0,1),title='Same 1,816 official-test photos');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
scatter=axes[1].scatter([float(x['true_longitude']) for x in rows],[float(x['true_latitude']) for x in rows],c=[min(float(x['error_km']),400) for x in rows],s=9,cmap='magma_r',vmin=0,vmax=400)
axes[1].set(xlabel='Longitude',ylabel='Latitude',title='Final model error by true location');fig.colorbar(scatter,ax=axes[1],label='Error (km; capped at 400)')
fig.savefig(D/'test_comparison.png',dpi=180);plt.close(fig)
lines=['# Final frozen-model official-test evaluation','',f"Frozen `full_expansion_v1`: **{s['median_km']:.1f} km median**, **{s['mean_km']:.1f} km mean**, on all **1,816** existing mainland official-test photos; 58,491 training references.",'','## Same-query comparison','','| Metric | Original hard gate | Final soft model |','|---|---:|---:|']
for k,label in [('median_km','Median error (km)'),('mean_km','Mean error (km)'),('p90_km','P90 error (km)'),('within_25_km','Within 25 km'),('within_50_km','Within 50 km'),('within_100_km','Within 100 km')]:
 formatter=(lambda x:f'{x*100:.2f}%') if k.startswith('within') else (lambda x:f'{x:.2f}')
 lines.append(f'| {label} | {formatter(old[k])} | {formatter(s[k])} |')
delta=r['paired_latest_minus_original']['median_km'];lo,hi=delta['bootstrap_95_percent_interval']
lines+=['',f"Paired median change (final − original): **{delta['latest_minus_original']:.1f} km**, approximate sequence-group bootstrap 95% interval **[{lo:.1f}, {hi:.1f}] km**; 1,000 resamples. This comparison combines increased reference coverage and model changes; it does not isolate a single component.",'','![Test comparison](test_comparison.png)','','## Protocol and checks','','- No fitting, tuning or photo filtering by outcome. The deployed predictor code was used with checksum-verified cached features from the same pinned encoder.','- All 2,000 saved development predictions reproduced before test scoring. All 1,816 test errors independently recomputed.','- No shared training/test IDs or capture sequences; minimum training gap exceeds 1 km. Model hash unchanged. Original test results preserved.','- Coordinates are used only for scoring and separation checks, never as query inputs.','- Timing covers cached-feature classification/retrieval/medoid, excluding encoding.','','## Interpretation and limitations','',*['- '+c for c in r['caveats']],'','## Reproduce','','```sh','project/.venv/bin/python project/scripts/evaluate_full_model_test.py','project/.venv/bin/python project/scripts/report_full_model_test.py','```','','The evaluator refuses to overwrite completed results. The reporting command is read-only with respect to the model and saved predictions. `protocol.json` was written before scoring; `metrics.json`, `predictions.csv`, and `verification.json` retain results and checksums.','']
(D/'README.md').write_text('\n'.join(lines))
print('Final test report and figure exported.')
