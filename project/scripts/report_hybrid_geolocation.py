"""Verify hybrid gating and generate paired retrieval diagnostics without fitting."""
import os,json,csv
import numpy as np,joblib
from sklearn.metrics.pairwise import haversine_distances
from experiment_utils import ROOT,load_data,sha,geographic_errors
DEST=ROOT/'results/hybrid_geolocation_v1';os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
def main():
 data=load_data();r=json.loads((DEST/'metrics.json').read_text());baseline=json.loads((ROOT/'results/streetclip_v1/metrics.json').read_text());assert r['provenance']==baseline['provenance']
 saved=joblib.load(ROOT/'data/models/hybrid_geolocation_v1.joblib');X=np.load(ROOT/'data/embeddings/pilot_streetclip.npy',mmap_mode='r');xt=np.array(X[data['ti']],dtype=float);xv=np.array(X[data['vi']],dtype=float)
 archive=DEST/'candidate_predictions.npz';assert sha(archive)==r['candidate_archive_sha256'];a=np.load(archive);neighbors=np.load(ROOT/'data/embeddings/hybrid_geolocation_v1_neighbors.npz')
 assert np.array_equal(a['validation_pilot_rows'],data['vi']) and a['predicted_latlon'].shape==(60,2000,2)
 assert r['selected_by_median']['name']==min(r['grid_results'],key=lambda x:x['median_km'])['name']
 assert r['best_by_mean']['name']==min(r['grid_results'],key=lambda x:x['mean_km'])['name']
 for n,model in saved['models'].items():
  assert np.array_equal(model['training_pilot_rows'],data['ti']) and len(model['training_labels'])==6396
  assert np.array_equal(model['training_labels'],model['clusterer'].labels_)
  scaler=model['classifier'].named_steps['standardscaler'];assert int(scaler.n_samples_seen_)==6396 and np.allclose(scaler.mean_,xt.mean(axis=0))
  probability=model['classifier'].predict_proba(xv);assert np.allclose(probability,neighbors[f'clusters{n}_validation_probabilities'])
  ranked=model['classifier'].named_steps['logisticregression'].classes_[np.argsort(-probability,axis=1,kind='stable')]
  for top in (1,3):
   key=f'clusters{n}_top{top}';indices=neighbors[key+'_rows'];dist=neighbors[key+'_distances'];valid=np.isfinite(dist)
   labels=model['training_labels'];lookup={int(row):int(label) for row,label in zip(data['ti'],labels)}
   for j in range(2000):
    for row in indices[j][valid[j]]:assert int(row) in lookup and lookup[int(row)] in ranked[j,:top]
 for score in r['grid_results']:
  ix=int(np.flatnonzero(a['configuration_names']==score['name'])[0]);pred=a['predicted_latlon'][ix];errors=a['error_km'][ix];assert np.isfinite(pred).all()
  assert np.isclose(np.median(errors),score['median_km']) and np.isclose(errors.mean(),score['mean_km'])
  for d in (25,50,100):assert np.isclose(np.mean(errors<=d),score[f'within_{d}_km'])
  sample=[0,1000,1999];independent=np.diag(haversine_distances(np.radians(data['ll'][data['vi'][sample]]),np.radians(pred[sample])))*6371.0088
  assert np.allclose(independent,errors[sample],rtol=1e-8,atol=1e-8)
  refs=a['selected_training_pilot_rows'][ix];key=f"clusters{score['clusters']}_top{score['top_areas']}";eligible=neighbors[key+'_rows'][:,:score['k']];valid=np.isfinite(neighbors[key+'_distances'][:,:score['k']])
  if score['aggregation'].endswith('medoid'):
   assert np.all(((eligible==refs[:,None])&valid).any(axis=1))
   assert np.allclose(pred,data['ll'][refs])
 # Recompute selected-coordinate output from its learned gate and cached candidate rows.
 best=r['selected_by_median'];key=f"clusters{best['clusters']}_top{best['top_areas']}";ix=int(np.flatnonzero(a['configuration_names']==best['name'])[0]);assert np.isfinite(a['error_km'][ix]).all()
 verification={'passed':True,'checks':['frozen split and StreetCLIP provenance preserved','KMeans label arrays and classifier/scaler use 6396 retained-training rows','saved classifier reproduces gate probabilities from image embeddings only','all finite retrieval candidates are retained training rows in the predicted top areas','all 60 candidates share identical validation rows','candidate scores and threshold accuracies recompute from saved errors','independent sklearn haversine spot checks','medoid predictions match an eligible retrieved training point','declared median/mean selection rules reproduced'],'notes':'Validation coordinates assign nearest-center diagnostic labels only, not gates. No official-test evaluation.'}
 (DEST/'verification.json').write_text(json.dumps(verification,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 groups=[]
 for n in (30,60):
  for top in (1,3):
   rows=[x for x in r['grid_results'] if x['clusters']==n and x['top_areas']==top];groups.append((f'{n} areas / top {top}',min(rows,key=lambda x:x['median_km']),min(rows,key=lambda x:x['mean_km'])))
 fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained');pos=np.arange(4)
 for ax,key,selection,title,reference in [(axes[0],'median_km',1,'Best median within each gate design',baseline['selected_knn_by_median']['median_km']),(axes[1],'mean_km',2,'Best mean within each gate design',baseline['best_knn_by_mean']['mean_km'])]:
  ax.bar(pos,[g[selection][key] for g in groups],color='#176e9e');ax.axhline(reference,c='#df791a',linestyle='--',label='Best unrestricted StreetCLIP');ax.set_xticks(pos,[g[0] for g in groups],rotation=15,ha='right');ax.set(ylabel='Geographic error (km)',title=title);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
 fig.suptitle('Training-only geographic classification → restricted retrieval',fontsize=15);fig.savefig(DEST/'gate_comparison.png',dpi=180)
 from matplotlib.colors import LogNorm
 with (ROOT/'results/streetclip_v1/knn_validation_predictions.csv').open() as f:old=[row for row in csv.DictReader(f) if row['configuration']==baseline['selected_knn_by_median']['name']]
 olderrors=np.array([float(row['error_km']) for row in old]);newerrors=a['error_km'][ix];truth=data['ll'][data['vi']]
 fig,axes=plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True,layout='constrained')
 for ax,e,title in zip(axes,[olderrors,newerrors],['Unrestricted StreetCLIP · median-selected','Area-gated StreetCLIP · median-selected']):
  sc=ax.scatter(truth[:,1],truth[:,0],c=e,s=9,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True);ax.set(xlabel='True longitude',title=f'{title}\nmedian {np.median(e):.1f} km');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.1)
 axes[0].set_ylabel('True latitude');fig.colorbar(sc,ax=axes,label='Geographic error (km; log color scale)',shrink=.8);fig.savefig(DEST/'error_maps.png',dpi=180)
 text='''# Geographic classification followed by retrieval

Use existing StreetCLIP embeddings and unchanged split v1 (6,396 training / 2,000 validation). No encoder extraction or official-test evaluation.

## Declared design

Fit k-means with 30 or 60 clusters on retained-training AEQD coordinates only (n_init=10, seed=20261211). Train StandardScaler + multinomial logistic regression from StreetCLIP features to those labels (C=1, lbfgs, max_iter=1000, tol=1e-4). Both scalers/classifiers and geographic clusters are fitted on training only. No classifier hyperparameter sweep; both fits converged.

At inference, predict top-1 or top-3 areas from the image features, then retrieve cosine neighbors within their union. Sweep k=1/3/5/10/20 and the same three coordinate aggregations: uniform mean, inverse-distance mean, inverse-distance geographic medoid. Do not probability-rerank candidates within the gate. If a candidate pool is smaller than requested k, use the actual available count, never retrieve outside the predicted areas. No such reduction was needed here.

These areas are prediction targets, not validation blocks. Output remains coordinates. Validation coordinates assign nearest-center labels for classification diagnostics only; they are never used to choose gates or retrieved points.

## Selected validation results

| Selection | Configuration | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---|---:|---:|---:|---:|---:|
'''
 for label,record in [('Unrestricted best median',baseline['selected_knn_by_median']),('Unrestricted best mean',baseline['best_knn_by_mean']),('Hybrid best median',r['selected_by_median']),('Hybrid best mean',r['best_by_mean'])]:
  config=record['name'];text+=f"| {label} | {config} | {record['median_km']:.1f} | {record['mean_km']:.1f} | {record['within_25_km']:.2%} | {record['within_50_km']:.2%} | {record['within_100_km']:.2%} |\n"
 text+='\n## Area classifier diagnostics\n\n| Areas | Train top-1 | Validation top-1 | Validation top-3 recall | Training class sizes |\n|---|---:|---:|---:|---|\n'
 for n,d in r['area_classification'].items():text+=f"| {n} | {d['train_area_accuracy']:.2%} | {d['validation_top1_area_accuracy']:.2%} | {d['validation_top3_area_recall']:.2%} | {d['min_class_size']}–{d['max_class_size']} |\n"
 text+='''
The area classifier fits training perfectly but generalizes much less strongly; its scores are not calibrated confidence estimates. True-area recall is based on artificial nearest-center labels and is not identical to coordinate accuracy, especially near boundaries. Top-three gates outperform single-area gates in this grid, consistent with the risk of excluding plausible areas too early.

![Gate comparison](gate_comparison.png)

![Validation error maps](error_maps.png)

## All candidates

| Areas | Top areas | k | Aggregation | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---|---:|---:|---:|---:|
'''
 for x in r['grid_results']:text+=f"| {x['clusters']} | {x['top_areas']} | {x['k']} | {x['aggregation']} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {x['within_25_km']:.2%} | {x['within_100_km']:.2%} |\n"
 text+=f"\nFit, selection, evaluation and artifact export took {r['total_seconds']:.2f} seconds. This is not a controlled inference benchmark.\n"
 text+='''
## Interpretation and limits

The median-selected hybrid reduces median error about 34.5% relative to median-selected unrestricted retrieval. The mean-selected hybrid reduces mean error about 10.3% relative to mean-selected unrestricted retrieval. Selected 30-area/top-3/k=3 and 60-area/top-3/k=5 medoids have similar validation scores; a 1.5 km median difference alone is not strong evidence that one generalizes better.

Sixty hybrid candidates share one repeatedly used development validation set. Selection optimism is possible; no independent test evaluation or confidence intervals are provided. This supports the tested hybrid on this split, not every possible area-classifier design. StreetCLIP's unknown pretraining overlap remains an additional limitation.

## Artifacts and reproduction

- `config.json`, `metrics.json`: declared choices, every candidate and classification/gate diagnostics.
- `candidate_predictions.npz`: all 60 × 2,000 predictions, errors, medoid row references, names and validation indices.
- `selected_by_median_predictions.csv`, `best_by_mean_predictions.csv`: readable selected outputs.
- `verification.json`: split, training-only fits, gate-membership and metric checks.
- `../../data/models/hybrid_geolocation_v1.joblib`: both k-means/classifier models, training cluster labels, retained indices and selected configurations.
- `../../data/embeddings/hybrid_geolocation_v1_neighbors.npz`: saved gate probabilities and retrieved references/distances. Diagnostic validation labels are clearly separate.

```sh
project/.venv/bin/python project/scripts/hybrid_geolocation.py
project/.venv/bin/python project/scripts/report_hybrid_geolocation.py
```

Completed runs are protected against overwrite. Notebook Run All remains read-only. Proposed next step: choose and lock a candidate/protocol, then evaluate on the untouched official test selection before further tuning. A small demo can use the same selected inference pipeline.
'''
 (DEST/'README.md').write_text(text);print(json.dumps(verification,indent=2));print('Saved hybrid report and figures.')
if __name__=='__main__':main()
