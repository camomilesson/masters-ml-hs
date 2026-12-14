"""Verify fixed holdout inference and render its report without changing models."""
import json,math
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_utils import ROOT,read_csv,sha,metrics,geographic_errors
D=ROOT/'results/holdout_comparison_v1';m=json.loads((D/'metrics.json').read_text());p=json.loads((D/'protocol.json').read_text());a=np.load(D/'predictions.npz');rows=read_csv(D/'holdout_manifest.csv');records=read_csv(D/'predictions.csv');names=list(p['models']);keys=p['analysis']['metrics'];truth=np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])
assert m['protocol_sha256']==sha(D/'protocol.json') and sha(D/'holdout_manifest.csv')==p['holdout_manifest_sha256'];assert sha(D/'predictions.csv')==m['predictions_sha256'];assert len(records)==3000
reproduction=json.loads((D/'development_reproduction.json').read_text());assert reproduction['passed'];assert datetime.fromisoformat(p['locked_utc'])<datetime.fromisoformat(reproduction['completed_utc'])<datetime.fromisoformat(m['scored_utc'])
assert np.array_equal(a['methods'],names) and np.array_equal(a['bootstrap_metric_names'],keys)
split=read_csv(ROOT/'audit/split_v1.csv');train=[r for r in split if r['split']=='train']+read_csv(ROOT/'results/data_expansion_v2/additional_training.csv')
for j,name in enumerate(names):
 cfg=p['models'][name];assert sha(ROOT/cfg['path'])==cfg['sha256'];selected=[r for r in records if r['method']==name];assert [r['id'] for r in selected]==[r['id'] for r in rows]
 err=geographic_errors(truth,a['predicted_latlon'][j]);assert np.allclose(err,a['error_km'][j],rtol=0,atol=1e-9)
 for key,value in metrics(err).items():assert abs(value-m['scores'][name][key])<1e-9
 for i,r in enumerate(selected):
  ref=int(a['selected_training_rows'][j,i]);assert 0<=ref<cfg['training_images'];assert train[ref]['id']==r['selected_training_id'];assert np.array_equal(a['predicted_latlon'][j,i],[float(train[ref]['latitude']),float(train[ref]['longitude'])])
 for ki,key in enumerate(keys):assert np.allclose(np.percentile(a['bootstrap_metrics'][j,:,ki],[2.5,97.5]),m['bootstrap_95_percent_intervals'][name][key],rtol=0,atol=1e-10)
 for q in np.linspace(0,999,10,dtype=int):
  lat1,lon1=map(math.radians,truth[q]);lat2,lon2=map(math.radians,a['predicted_latlon'][j,q]);dl=lon2-lon1
  numerator=math.hypot(math.cos(lat2)*math.sin(dl),math.cos(lat1)*math.sin(lat2)-math.sin(lat1)*math.cos(lat2)*math.cos(dl));denominator=math.sin(lat1)*math.sin(lat2)+math.cos(lat1)*math.cos(lat2)*math.cos(dl)
  assert abs(6371.0088*math.atan2(numerator,denominator)-err[q])<1e-8
# Audit first ten paired bootstrap draws independently from stored errors and seed.
rng=np.random.default_rng(p['analysis']['seed'])
for rep in range(10):
 ix=rng.integers(0,1000,1000)
 for j in range(3):
  score=metrics(a['error_km'][j,ix]);assert np.allclose([score[k] for k in keys],a['bootstrap_metrics'][j,rep],rtol=0,atol=1e-10)
for title,left,right in [('expanded_soft_minus_expanded_hard',2,1),('expanded_hard_minus_original_hard',1,0)]:
 for ki,key in enumerate(keys):
  report=m['paired_comparisons'][title][key];assert abs(report['difference']-(m['scores'][names[left]][key]-m['scores'][names[right]][key]))<1e-10
  assert np.allclose(np.percentile(a['bootstrap_metrics'][left,:,ki]-a['bootstrap_metrics'][right,:,ki],[2.5,97.5]),report['bootstrap_95_percent_interval'],rtol=0,atol=1e-10)
# Existing official-test cache and model must retain their original recorded hashes.
official=json.loads((ROOT/'results/final_test_v1/metrics.json').read_text());assert sha(ROOT/'data/embeddings/test_streetclip.npy')==official['test_embedding_sha256'];assert sha(ROOT/'data/models/final_geolocation_v1.joblib')==official['model_sha256']
verification={'passed':True,'all3000_predictions_and_metrics_verified':True,'model_hashes_unchanged':True,'development_predictions_reproduced_before_holdout':True,'bootstrap_intervals_and_paired_differences_verified':True,'independent_great_circle_checks':30,'paired_bootstrap_draws_independently_recomputed':10,'geometry_and_crc_audit_passed':m['geometry_audit']['passed'],'official_test_model_and_cache_unchanged':True,'protocol_sha256':sha(D/'protocol.json')};(D/'verification.json').write_text(json.dumps(verification,indent=2))
labels={'original_hard':'Original hard gate (6,396)','expanded_hard':'Expanded hard gate (26,396)','expanded_soft':'Expanded soft λ=0.005 (26,396)'}
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for j,name in enumerate(names):
 e=np.sort(a['error_km'][j]);cdf=np.arange(1,1001)/1000*100
 for ax in axes:ax.plot(e,cdf,label=labels[name])
axes[0].set_xlim(0,150);axes[1].set_xlim(0,1000)
for ax in axes:ax.set(xlabel='Geographic error (km)',ylabel='Holdout images within error (%)');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Fixed comparison on reserved 1,000-image holdout · uneven geography');fig.tight_layout();fig.savefig(D/'error_cdf.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,5),sharex=True,sharey=True)
for j,(ax,name) in enumerate(zip(axes,names)):
 sc=ax.scatter(truth[:,1],truth[:,0],c=a['error_km'][j],s=9,vmin=0,vmax=500,cmap='magma_r');ax.set_title(labels[name]);ax.set_xlabel('Longitude');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.15)
axes[0].set_ylabel('Latitude');fig.colorbar(sc,ax=axes.ravel().tolist(),label='Error km (colour capped at500)',shrink=.8);fig.suptitle('Error at true holdout locations (same queries for each model)');fig.savefig(D/'error_maps.png',dpi=150,bbox_inches='tight');plt.close(fig)
text='''# Reserved-holdout comparison — fixed three-model evaluation

Compare original6,396-reference hard gate, expanded26,396-reference hard gate and expanded26,396-reference soft ranking at λ=0.005. All use60 training-only geographic clusters and a five-neighbour geographic medoid weighted by original inverse cosine distance. Classifiers/references/settings are unchanged; no refit or selection from these scores.

The manifest and model hashes plus paired-bootstrap analysis were locked before holdout inference. All three pipelines reproduced their prior2,000-image validation predictions before any holdout predictions. Each method sees exactly the same1,000 images from unique, unseen capture sequences. The minimum training–holdout gap is1.000km (expanded references); no shared training IDs or sequences. All JPEGs passed size/CRC checks. Official test is not rescored.

| Fixed approach | Median km | Mean km | P90 km | Within25km | Within50km | Within100km |
|---|---:|---:|---:|---:|---:|---:|
'''
for name in names:
 s=m['scores'][name];text+=f"| {labels[name]} | {s['median_km']:.1f} | {s['mean_km']:.1f} | {s['p90_km']:.1f} | {s['within_25_km']:.1%} | {s['within_50_km']:.1%} | {s['within_100_km']:.1%} |\n"
text+='\n## Paired improvements and uncertainty\n\nApproximate95% percentile intervals from2,000 paired sequence-bootstrap draws; since every sequence has one image, this equals paired image resampling. These intervals do not capture all spatial/photographer dependence. Negative error differences favour the first model.\n\n| Comparison | Median difference km [95% interval] | Mean difference km [95% interval] |\n|---|---:|---:|\n'
for title in m['paired_comparisons']:
 c=m['paired_comparisons'][title];vals=[]
 for key in ['median_km','mean_km']:
  x=c[key];lo,hi=x['bootstrap_95_percent_interval'];vals.append(f"{x['difference']:+.1f} [{lo:+.1f}, {hi:+.1f}]")
 text+=f"| {title.replace('_',' ')} | {' | '.join(vals)} |\n"
soft=m['scores']['expanded_soft'];hard=m['scores']['expanded_hard'];orig=m['scores']['original_hard']
text+=f"\nSoft minus expanded hard: median difference{soft['median_km']-hard['median_km']:+.1f}km; mean difference{soft['mean_km']-hard['mean_km']:+.1f}km. Expanded hard minus original: median difference{hard['median_km']-orig['median_km']:+.1f}km; mean difference{hard['mean_km']-orig['mean_km']:+.1f}km. These are paired comparisons on this selected holdout, not changes measured against development scores.\n\n"
text+='\n## Development versus fresh holdout\n\n| Model | Development median / mean km | Holdout median / mean km |\n|---|---:|---:|\n'
dev={'original_hard':json.loads((ROOT/'results/hybrid_geolocation_v1/metrics.json').read_text())['selected_by_median'],'expanded_hard':json.loads((ROOT/'results/soft_weighting_v1/metrics.json').read_text())['hard_baseline'],'expanded_soft':json.loads((ROOT/'results/soft_weighting_v1/metrics.json').read_text())['selected_by_median']}
for name in names:text+=f"| {labels[name]} | {dev[name]['median_km']:.1f} / {dev[name]['mean_km']:.1f} | {m['scores'][name]['median_km']:.1f} / {m['scores'][name]['mean_km']:.1f} |\n"
text+='''
![Holdout error distributions](error_cdf.png)

![Holdout spatial errors](error_maps.png)

## Interpretation limits

This holdout was reserved from unused official-training sequences, not a new independent collection or the official test. Selection required new sequences and a1km gap from every existing pilot image, which restricts the available geography. Catalonia contributes235 images, Murcia2 and Castilla-La Mancha4. Absolute scores therefore describe this selected sample; do not treat them as population-representative Spain accuracy or make reliable region-level claims from tiny groups. The paired comparisons are more informative than directly comparing absolute scores across validation/official-test/this holdout. Geographic labels entered scoring only, after fixed predictions.

The earlier official-test99.7/169.0km result belongs to the original6,396-reference model. It must not be relabelled as performance of the expanded or soft model. External StreetCLIP pretraining overlap remains unknown. Seeing these holdout scores makes this set exposed for subsequent development; no further tuning was done from these outcomes.

All recorded model hashes stay unchanged. Independent verification checks all3,000 predictions, recomputed metrics, intervals, sampled bootstrap draws and great-circle distances. The original official-test model and feature cache hashes are also unchanged. Notebook Run All remains read-only.

Artifacts: protocol.json, holdout_manifest.csv, geometry_audit.json, extraction.json, development_reproduction.json, metrics.json, predictions.csv/npz, verification.json, plots; holdout features/IDs under data/embeddings/holdout_v1_streetclip*. Scripts: lock_holdout_v1.py, extract_holdout_v1.py, evaluate_holdout_v1.py, report_holdout_v1.py. Completed protocols/features/scores are protected from accidental overwrite.
'''
(D/'README.md').write_text(text);print(json.dumps(verification,indent=2))
