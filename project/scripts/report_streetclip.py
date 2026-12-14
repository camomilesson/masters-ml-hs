"""Verify StreetCLIP results and compare matched model choices with ResNet18."""
import os,json,csv
import numpy as np,joblib
from sklearn.metrics.pairwise import haversine_distances
from experiment_utils import ROOT,load_data,sha,geographic_errors
DEST=ROOT/'results/streetclip_v1'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
def read_csv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
 data=load_data();r=json.loads((DEST/'metrics.json').read_text());ex=json.loads((DEST/'extraction.json').read_text());bench=json.loads((DEST/'extraction_benchmark.json').read_text());origin=json.loads((DEST/'model_provenance.json').read_text())
 previous_knn=json.loads((ROOT/'results/knn_sweep_v1/metrics.json').read_text());previous_ridge=json.loads((ROOT/'results/ridge_sweep_v1/metrics.json').read_text())
 assert r['provenance']['split_csv_sha256']==data['provenance']['split_csv_sha256']==previous_knn['provenance']['split_csv_sha256']
 X=np.load(ROOT/'data/embeddings/pilot_streetclip.npy',mmap_mode='r');assert X.shape==(10000,768) and np.isfinite(X).all() and np.all(np.linalg.norm(X,axis=1)>0)
 assert sha(ROOT/'data/embeddings/pilot_streetclip.npy')==ex['embedding_sha256']==r['provenance']['embedding_sha256']
 assert [row['id'] for row in read_csv(ROOT/'data/embeddings/pilot_streetclip_ids.csv')]==[row['id'] for row in data['split']]
 assert r['configuration']['neighbors']==previous_knn['configuration']['neighbors']
 assert r['configuration']['alphas']==previous_ridge['configuration']['alphas']
 assert r['selected_knn_by_median']['name']==min(r['knn_grid'],key=lambda x:x['median_km'])['name']
 assert r['best_knn_by_mean']['name']==min(r['knn_grid'],key=lambda x:x['mean_km'])['name']
 assert r['selected_ridge']['alpha']==min(r['ridge_grid'],key=lambda x:x['validation']['median_km'])['alpha']
 p=DEST/'knn_validation_predictions.csv';assert sha(p)==r['knn_predictions_sha256'];pred=read_csv(p);trainids={data['split'][i]['id'] for i in data['ti']};byname={}
 for score in r['knn_grid']:
  rows=[row for row in pred if row['configuration']==score['name']];byname[score['name']]=rows
  assert [row['id'] for row in rows]==[data['split'][i]['id'] for i in data['vi']]
  errors=np.array([float(row['error_km']) for row in rows]);assert np.isclose(np.median(errors),score['median_km']) and np.isclose(errors.mean(),score['mean_km'])
  for d in (25,50,100):assert np.isclose(np.mean(errors<=d),score[f'within_{d}_km'])
  assert all(not row['selected_training_id'] or row['selected_training_id'] in trainids for row in rows)
  sample=[0,1000,1999];ll=np.array([[float(rows[k]['pred_latitude']),float(rows[k]['pred_longitude'])] for k in sample]);truth=data['ll'][data['vi'][sample]]
  independent=np.diag(haversine_distances(np.radians(truth),np.radians(ll)))*6371.0088;assert np.allclose(independent,errors[sample],rtol=1e-8,atol=1e-8)
 one=[x for x in r['knn_grid'] if x['k']==1];assert np.ptp([x['median_km'] for x in one])<1e-7
 p=DEST/'ridge/predictions.csv';assert sha(p)==r['ridge_predictions_sha256'];ridgepred=read_csv(p)
 for role,indices in [('train',data['ti']),('validation',data['vi'])]:
  selected=[row for row in ridgepred if row['split']==role];assert [row['id'] for row in selected]==[data['split'][i]['id'] for i in indices]
  e=np.array([float(row['error_km']) for row in selected]);m=r['selected_ridge'][role];assert np.isclose(np.median(e),m['median_km']) and np.isclose(e.mean(),m['mean_km'])
 model=joblib.load(ROOT/'data/models/streetclip_ridge_v1.joblib')['model'];scaler=model.named_steps['standardscaler'];assert int(scaler.n_samples_seen_)==6396 and scaler.n_features_in_==768
 assert np.allclose(scaler.mean_,np.array(X[data['ti']],dtype=np.float64).mean(axis=0))
 rows=[row for row in ridgepred if row['split']=='validation'];sample=[0,1000,1999];prediction=data['unproject'](model.predict(np.array(X[data['vi'][sample]],dtype=np.float64)))
 assert np.allclose(prediction,[[float(rows[k]['pred_latitude']),float(rows[k]['pred_longitude'])] for k in sample],rtol=0,atol=1e-8)
 nn=joblib.load(ROOT/'data/models/streetclip_knn_v1.joblib');assert np.array_equal(nn['training_pilot_rows'],data['ti']) and nn['neighbor_index'].n_samples_fit_==6396
 checks={'passed':True,'checks':['same frozen split and image order as ResNet18','StreetCLIP embedding cache hash/shape/finiteness verified','same eight-alpha ridge and five-k/three-aggregation search spaces','all 15 candidates share the same 2000 validation IDs','candidate metrics and threshold scores recompute from prediction CSVs','independent sklearn haversine error spot checks','medoids reference retained training IDs only','ridge scaler fit to 6396 retained-training feature rows','serialized selected ridge reproduces saved predictions','k=1 aggregation controls agree and selected configurations minimize declared criteria']}
 (DEST/'verification.json').write_text(json.dumps(checks,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 labels={'uniform_projected_mean':'Uniform coordinate mean','inverse_distance_projected_mean':'Distance-weighted mean','inverse_distance_geographic_medoid':'Distance-weighted medoid'}
 fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
 for method in r['configuration']['aggregations']:
  selected=[x for x in r['knn_grid'] if x['aggregation']==method]
  for ax,key,title in zip(axes,['median_km','mean_km','within_25_km'],['Median error (km)','Mean error (km)','Within 25 km (%)']):
   ax.plot([x['k'] for x in selected],[x[key]*(100 if key=='within_25_km' else 1) for x in selected],marker='o',label=labels[method]);ax.set(xlabel='Number of neighbors k',title=title);ax.set_xticks(r['configuration']['neighbors']);ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('StreetCLIP: full kNN sweep on frozen split v1',fontsize=15);fig.savefig(DEST/'knn_sweep.png',dpi=180)
 # Matched settings isolate the changed representation package; tuning summaries are separate.
 pairs=[('1-NN',previous_knn['grid_results'][0],r['knn_grid'][0]),('k=10 weighted mean',next(x for x in previous_knn['grid_results'] if x['name']=='k10_inverse_distance_projected_mean'),next(x for x in r['knn_grid'] if x['name']=='k10_inverse_distance_projected_mean')),('k=20 weighted medoid',next(x for x in previous_knn['grid_results'] if x['name']=='k20_inverse_distance_geographic_medoid'),next(x for x in r['knn_grid'] if x['name']=='k20_inverse_distance_geographic_medoid')),('Ridge alpha=1,000',next(x for x in previous_ridge['grid_results'] if x['alpha']==1000)['validation'],next(x for x in r['ridge_grid'] if x['alpha']==1000)['validation'])]
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');pos=np.arange(len(pairs));width=.36
 for ax,key,title in zip(axes,['median_km','mean_km'],['Validation median error (km)','Validation mean error (km)']):
  ax.bar(pos-width/2,[p[1][key] for p in pairs],width,label='ResNet18');ax.bar(pos+width/2,[p[2][key] for p in pairs],width,label='StreetCLIP');ax.set_xticks(pos,[p[0] for p in pairs],rotation=15,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend()
 fig.suptitle('Same images, split and prediction settings; different pretrained representation',fontsize=14);fig.savefig(DEST/'encoder_comparison.png',dpi=180)
 from matplotlib.colors import LogNorm
 name=r['selected_knn_by_median']['name'];bestrows=byname[name];errors=np.array([float(x['error_km']) for x in bestrows]);oldpath=ROOT/'results/knn_sweep_v1/validation_predictions.csv';oldrows=[x for x in read_csv(oldpath) if x['configuration']==previous_knn['selected_by_median']['name']];olde=np.array([float(x['error_km']) for x in oldrows])
 fig,axes=plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True,layout='constrained');truth=data['ll'][data['vi']]
 for ax,e,title in zip(axes,[olde,errors],['ResNet18: median-selected kNN','StreetCLIP: median-selected kNN']):
  sc=ax.scatter(truth[:,1],truth[:,0],c=e,s=9,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True);ax.set(xlabel='True longitude',title=f'{title}\nmedian {np.median(e):.1f} km');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.1)
 axes[0].set_ylabel('True latitude');fig.colorbar(sc,ax=axes,label='Geographic error (km; log color scale)',shrink=.8);fig.suptitle('Validation error by true photo location',fontsize=15);fig.savefig(DEST/'error_maps.png',dpi=180)
 text=f'''# StreetCLIP: representation and coordinate-model comparison

Pinned model: `geolocal/StreetCLIP`, revision `{origin['revision']}`. Vision transformer with projected 768-dimensional image features, evaluated in float32 on MPS. Text-model weights from the shared checkpoint are unused. Use the pinned official image processor: RGB, bicubic resize to 336, center crop 336, CLIP normalization. Store unnormalized projected features; cosine retrieval normalizes implicitly, ridge uses train-only StandardScaler.

## Extraction benchmark and full cache

| Batch | Benchmark images | Seconds | Images/sec |
|---|---:|---:|---:|
'''
 for x in bench['results']:text+=f"| {x['batch_size']} | {x['images']} | {x['seconds']:.2f} | {x['images_per_second']:.2f} |\n"
 text+=f"\nBatch {bench['selected_batch_size']} selected by throughput. Benchmark feature max absolute difference across tested batch sizes: {bench['batch_consistency_max_abs_difference']:.8f}. Full extraction: **{ex['elapsed_seconds']:.1f} seconds** / **{ex['images_per_second']:.2f} images/sec** for 10,000 images. Cache: 10,000 × 768 float32, {ex['cache_bytes']/1e6:.2f} MB. Timing includes decoding/preprocessing, inference, CPU copy and synchronization; model loading and warmup are excluded. Incremental cache writes/flushes are included in full-run time.\n"
 text+='''
## Evaluation protocol

Same 6,396 retained training and 2,000 validation images, unchanged split v1 and 1 km buffer. All excluded images stay out of fitting/retrieval, though their frozen embeddings are cached for future reuse. Official test data is never loaded. Only the image representation package changes: architecture, model size, resolution and pretraining differ, so this is not an architecture-only comparison.

Repeat the same ridge alphas (0.01 through 100,000, eight candidates) and kNN k=1/3/5/10/20 with uniform coordinate mean, inverse-distance coordinate mean and inverse-distance geographic medoid. All coordinate means/regression use the same AEQD kilometers and inverse conversion. Primary selection remains validation median error; also summarize best kNN mean. These are development-validation-selected estimates after multiple experiments, not final test results.

## Matched prediction settings

| Settings | Encoder | Median km | Mean km | Within 25 km | Within 100 km |
|---|---|---:|---:|---:|---:|
'''
 for label,old,new in pairs:
  for encoder,x in [('ResNet18',old),('StreetCLIP',new)]:text+=f"| {label} | {encoder} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {x['within_25_km']:.2%} | {x['within_100_km']:.2%} |\n"
 text+='\n![Matched encoder comparison](encoder_comparison.png)\n\n## Selected configurations\n\n| Model selection | Configuration | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |\n|---|---|---:|---:|---:|---:|---:|\n'
 for label,config,x in [('Ridge by median',f"alpha={r['selected_ridge']['alpha']}",r['selected_ridge']['validation']),('kNN by median',r['selected_knn_by_median']['name'],r['selected_knn_by_median']),('kNN best mean',r['best_knn_by_mean']['name'],r['best_knn_by_mean'])]:text+=f"| {label} | {config} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {x['within_25_km']:.2%} | {x['within_50_km']:.2%} | {x['within_100_km']:.2%} |\n"
 text+='\n## All kNN candidates\n\n| k | Aggregation | Median km | Mean km | Within 25 km | Within 100 km |\n|---|---|---:|---:|---:|---:|\n'
 for x in r['knn_grid']:text+=f"| {x['k']} | {labels[x['aggregation']]} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {x['within_25_km']:.2%} | {x['within_100_km']:.2%} |\n"
 text+='\n![StreetCLIP k sweep](knn_sweep.png)\n\n![Validation error maps](error_maps.png)\n\n## Ridge grid\n\n| Alpha | Train median km | Validation median km | Validation mean km |\n|---|---:|---:|---:|\n'
 for x in r['ridge_grid']:text+=f"| {x['alpha']} | {x['train']['median_km']:.1f} | {x['validation']['median_km']:.1f} | {x['validation']['mean_km']:.1f} |\n"
 text+='''
## Provenance and limitations

StreetCLIP was pretrained on an unreleased set of geotagged street imagery. Pretraining overlap with our photographs cannot be independently ruled out. Treat it as an external pretrained reference, not a clean proof of generalization to images absent from all prior training. The model card lists CC BY-NC 4.0. No encoder fine-tuning, text prompting or external location API is used here.

One development split is reused for selection; no multiple-seed confidence estimates or official-test evaluation. Best k values are best within the declared grid, not global optima.

## Artifacts and reproduction

- `model_provenance.json`, `extraction_config.json`, `extraction_benchmark.json`, `extraction.json`: pinned weights, preprocessing, measured extraction cost and cache checksum.
- `evaluation_config.json`, `metrics.json`: exact grids, every score and selected models.
- `knn_validation_predictions.csv`, `ridge/predictions.csv`: aligned predictions with coordinate errors; `verification.json`: completed integrity checks.
- `../../data/embeddings/pilot_streetclip.npy`, `pilot_streetclip_ids.csv`: complete features and label/ID alignment.
- `../../data/models/streetclip_{knn,ridge}_v1.joblib`: selected model artifacts; original ResNet18 caches/models remain preserved.

```sh
project/.venv/bin/python project/scripts/extract_streetclip.py --mode benchmark
project/.venv/bin/python project/scripts/extract_streetclip.py --mode extract
project/.venv/bin/python project/scripts/evaluate_streetclip.py
project/.venv/bin/python project/scripts/report_streetclip.py
```

Extraction resumes from its progress file if incomplete; completed caches and evaluation runs are protected against overwrite. Notebook Run All remains read-only. Source: [StreetCLIP model card](https://huggingface.co/geolocal/StreetCLIP).
'''
 (DEST/'README.md').write_text(text);print(json.dumps(checks,indent=2));print('Saved StreetCLIP verification, report and figures.')
if __name__=='__main__':main()
