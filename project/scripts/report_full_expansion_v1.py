"""Summarize the fixed expansion and refresh the artifact-reading notebook."""
import json,csv,os
from pathlib import Path
_cache=Path(__file__).resolve().parents[1]/'.cache'
os.environ.setdefault('MPLCONFIGDIR',str(_cache/'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(_cache))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from experiment_utils import ROOT,read_csv,sha,load_data,geographic_errors,metrics
D=ROOT/'results/full_expansion_v1'
def main():
    m=json.loads((D/'metrics.json').read_text());v=json.loads((D/'verification.json').read_text());assert v['passed']
    p=json.loads((D/'protocol.json').read_text());rows=read_csv(D/'training_manifest.csv');assert sha(D/'training_manifest.csv')==p['training_manifest_sha256']
    d=load_data();a=np.load(D/'validation_predictions.npz');truth=d['ll'][d['vi']]
    for key,pred in [('baseline',a['baseline_latlon']),('expanded',a['predicted_latlon'])]:
        recomputed=metrics(geographic_errors(truth,pred))
        for k,value in recomputed.items():assert np.isclose(value,m[key][k])
    errors=geographic_errors(truth,a['predicted_latlon']);baseline=geographic_errors(truth,a['baseline_latlon'])
    regional=[]
    for region in sorted({r['region'] for r in d['split']}):
        mask=np.array([d['split'][i]['region']==region for i in d['vi']]);regional.append({'region':region,'validation_images':int(mask.sum()),'training_images':sum(r['region']==region for r in rows),'baseline_median_km':float(np.median(baseline[mask])),'expanded_median_km':float(np.median(errors[mask]))})
    with (D/'regional_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(regional[0]));w.writeheader();w.writerows(regional)
    with (D/'validation_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','region','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','baseline_error_km'])
        for j,i in enumerate(d['vi']):w.writerow([d['split'][i]['id'],d['split'][i]['region'],*truth[j],*a['predicted_latlon'][j],errors[j],baseline[j]])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for label,e in [('26,396 references',baseline),('58,491 references',errors)]:axes[0].plot(np.sort(e),np.arange(1,len(e)+1)/len(e),label=label)
    axes[0].set(xlabel='Geographic error (km)',ylabel='Fraction of queries',title='Development validation · fixed soft weighting');axes[0].legend();axes[0].grid(alpha=.2)
    pts=axes[1].scatter(truth[:,1],truth[:,0],c=np.minimum(errors,500),s=7,cmap='magma_r');axes[1].set(xlabel='Longitude',ylabel='Latitude',title='Expanded model · errors capped at 500 km');fig.colorbar(pts,ax=axes[1],label='Error (km)');fig.savefig(D/'development_comparison.png',dpi=160);plt.close(fig)
    def line(label,x):return f"| {label} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {100*x['within_25_km']:.2f}% | {100*x['within_100_km']:.2f}% |"
    table='| Fixed soft-weighting model | Median km | Mean km | Within 25 km | Within 100 km |\n|---|---:|---:|---:|---:|\n'+line('26,396 references',m['baseline'])+'\n'+line('58,491 references',m['expanded'])+'\n'
    text='# All-eligible mainland expansion — fixed development comparison\n\n'+table+'\nAll 58,491 eligible official-training mainland photos are used. The existing 26,396 references are retained and 32,095 added. All 2,000 development, 1,000 previously reserved holdout and 1,816 official-test IDs and capture sequences are excluded, with >=1 km training separation from each evaluation set. No sequence cap is imposed on training. The 58,491 photos cover 13,103 sequences (previously 12,580); most additions are extra views from existing sequences.\n\nThe pinned frozen StreetCLIP encoder and preprocessing are unchanged. Geographic KMeans (60 clusters, n_init=10, seed=20261211) and StandardScaler + LogisticRegression (C=1, max_iter=1000, tol=1e-4) are refitted. Soft lambda=0.005, k=5 and inverse-original-cosine-distance weighted geographic medoid remain fixed. No hyperparameter search.\n\nOnly the existing development validation is scored. This set has been reused for earlier model selection; results are development estimates, not independent generalization evidence. Both other evaluations remain unscored by this model. Earlier official-test and reserved-holdout scores belong to their original models. More images also change within-sequence diversity and geographic density, so these factors are not isolated. External pretraining overlap remains unknown.\n\n![Development comparison](development_comparison.png)\n\nVerification reproduced all baseline predictions, independently checked all 2,000 geographic errors and 30 sampled rankings/medoids, and preserved prior model/evaluation hashes. A further 16 raw-image checks reproduced reused and new embeddings within 1e-4 absolute/relative tolerance. See protocol.json, extraction.json, metrics.json, verification.json, encoder_verification.json and regional_metrics.csv.\n\nResume with `project/.venv/bin/python -u project/scripts/full_expansion_v1.py` from repository root; completed artifacts are reused. The script rechecks downloaded JPEG checksums. Model: `data/models/full_expansion_v1.joblib`; embedding cache: `data/embeddings/full_expansion_v1_streetclip.npy` (both ignored by Git).\n'
    (D/'README.md').write_text(text)
    plan=ROOT/'docs/PLAN.md';s=plan.read_text();s='\n'.join(l for l in s.split('\n') if not l.startswith('**Active run — 14 December:'))
    summary=f"**Latest milestone — 14 December:** fixed all-eligible expansion completed with 58,491 training references. Development median/mean {m['expanded']['median_km']:.1f}/{m['expanded']['mean_km']:.1f} km versus {m['baseline']['median_km']:.1f}/{m['baseline']['mean_km']:.1f} km for the fixed 26,396-reference soft model. No tuning; held-out sequences and >=1 km buffers preserved against all three evaluation sets. Reserved holdout and official test not rescored. See [full expansion report](results/full_expansion_v1/README.md)."
    if '**Latest milestone — 14 December:**' not in s:s=s.replace('## Resume here\n','## Resume here\n\n'+summary+'\n')
    if '## All-eligible mainland expansion v1 — complete' not in s:s+='\n\n## All-eligible mainland expansion v1 — complete\n\n'+table+'\nSame fixed method, new clusters/classifier and larger reference pool. Development-only comparison; no new independent test estimate. See [report](results/full_expansion_v1/README.md), protocol and verification. Training references have no IDs/sequences in common with any evaluation cohort and >=1 km separation. Current and earlier packages are preserved; decide demo default explicitly.\n'
    plan.write_text(s)
    import nbformat
    path=ROOT/'main.ipynb';nb=nbformat.read(path,4);opening=nb.cells[0].source
    if '**Latest milestone — 14 December:**' not in opening:opening=opening.replace('## Key results so far',summary+'\n\n## Key results so far')
    nb.cells[0].source=opening
    heading='## 8. All-eligible mainland expansion — fixed development comparison'
    if not any(heading in c.source for c in nb.cells):
        nb.cells.extend([nbformat.v4.new_markdown_cell(heading+'\n\n'+text.replace('# All-eligible mainland expansion — fixed development comparison\n\n','').replace('![Development comparison](development_comparison.png)','![Development comparison](results/full_expansion_v1/development_comparison.png)')),nbformat.v4.new_code_cell("import json\nfrom pathlib import Path\n_full_root = Path.cwd() if (Path.cwd() / 'results').exists() else Path.cwd() / 'project'\n_full_scores = json.loads((_full_root / 'results/full_expansion_v1/metrics.json').read_text())\n_full_checks = json.loads((_full_root / 'results/full_expansion_v1/verification.json').read_text())\nassert _full_checks['passed']\n_full_scores")])
    nbformat.validate(nb);nbformat.write(nb,path)
    print(table,flush=True)
if __name__=='__main__':main()
