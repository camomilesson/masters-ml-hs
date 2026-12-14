"""Predeclared k/aggregation sweep on original frozen embeddings and split_v1."""
import csv,json,time,os
from datetime import datetime,timezone
import numpy as np,joblib
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,load_data,initialize,sha,geographic_errors,metrics
CONFIG={'neighbors':[1,3,5,10,20],'metric':'cosine','features':'original frozen ResNet18 embeddings, no StandardScaler','aggregations':['uniform_projected_mean','inverse_distance_projected_mean','inverse_distance_geographic_medoid'],'weights':'inverse cosine distance; if exact zero-distance matches exist, distribute weight only among them','primary_selection':'minimum validation median km, first grid candidate wins ties','secondary_summary':'also report minimum validation mean km without replacing the primary criterion','coordinate_means':'AEQD projected kilometers, then inverse transform','medoid':'choose an actual retrieved training point minimizing inverse-cosine-distance-weighted sum of haversine distances to the k retrieved points','threads':6}
def weights(distance):
 zero=distance==0;haszero=zero.any(axis=1,keepdims=True)
 w=np.where(haszero,zero.astype(float),1/np.maximum(distance,np.finfo(float).tiny));return w/w.sum(axis=1,keepdims=True)
def main():
 dest=ROOT/'results/knn_sweep_v1';initialize(dest,CONFIG);data=load_data();t=time.perf_counter()
 with threadpool_limits(limits=6):
  model=NearestNeighbors(n_neighbors=20,metric='cosine',algorithm='brute',n_jobs=1).fit(data['Xtrain']);distance,local=model.kneighbors(data['Xval'])
 queryseconds=time.perf_counter()-t;distance=np.maximum(distance,0);neighbors=data['ti'][local];assert all(data['split'][i]['split']=='train' for i in neighbors.ravel())
 rows=[];predictions={};reference_ids={};started=time.perf_counter()
 for k in CONFIG['neighbors']:
  w=weights(distance[:,:k]);ll=data['ll'][neighbors[:,:k]];xy=data['ytrain'][local[:,:k]]
  rad=np.radians(ll);dlat=rad[:,:,None,0]-rad[:,None,:,0];dlon=rad[:,:,None,1]-rad[:,None,:,1]
  hav=np.sin(dlat/2)**2+np.cos(rad[:,:,None,0])*np.cos(rad[:,None,:,0])*np.sin(dlon/2)**2
  pairwise=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)));cost=(pairwise*w[:,None,:]).sum(axis=2);chosen=np.argmin(cost,axis=1)
  for method in CONFIG['aggregations']:
   name=f'k{k}_{method}';start=time.perf_counter()
   if method=='uniform_projected_mean':pred=data['unproject'](xy.mean(axis=1));ref=['']*len(pred)
   elif method=='inverse_distance_projected_mean':pred=data['unproject']((xy*w[:,:,None]).sum(axis=1));ref=['']*len(pred)
   else:
    selected=neighbors[np.arange(len(neighbors)),chosen];pred=data['ll'][selected].copy();ref=[data['split'][i]['id'] for i in selected]
   assert pred.shape==(2000,2) and np.isfinite(pred).all()
   scores=metrics(geographic_errors(data['ll'][data['vi']],pred));entry={'name':name,'k':k,'aggregation':method,**scores,'aggregation_and_metric_seconds':time.perf_counter()-start};rows.append(entry);predictions[name]=pred;reference_ids[name]=ref
   print(name,'median',round(scores['median_km'],1),'mean',round(scores['mean_km'],1),'within25',round(scores['within_25_km']*100,2),flush=True)
 best=min(rows,key=lambda x:x['median_km']);meanbest=min(rows,key=lambda x:x['mean_km']);baseline=json.loads((ROOT/'results/baselines_v1/metrics.json').read_text())['models']['nearest_neighbor']
 for row in rows:
  if row['k']==1:assert abs(row['median_km']-baseline['median_km'])<1e-7 and abs(row['mean_km']-baseline['mean_km'])<1e-7
 p=dest/'validation_predictions.csv'
 with p.open('w',newline='') as f:
  fields=['configuration','pilot_row','id','region','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for name,pred in predictions.items():
   errors=geographic_errors(data['ll'][data['vi']],pred)
   for j,i in enumerate(data['vi']):writer.writerow({'configuration':name,'pilot_row':int(i),'id':data['split'][i]['id'],'region':data['split'][i]['region'],'true_latitude':data['ll'][i,0],'true_longitude':data['ll'][i,1],'pred_latitude':pred[j,0],'pred_longitude':pred[j,1],'error_km':errors[j],'selected_training_id':reference_ids[name][j]})
 modeldir=ROOT/'data/models';joblib.dump({'neighbor_index':model,'training_pilot_rows':data['ti'],'configuration':CONFIG,'selected':best,'provenance':data['provenance']},modeldir/'knn_sweep_v1.joblib')
 np.savez(ROOT/'data/embeddings/knn_sweep_v1_neighbors.npz',training_pilot_rows=neighbors,cosine_distances=distance,validation_pilot_rows=data['vi'])
 report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'grid_results':rows,'selected_by_median':best,'best_by_mean':meanbest,'index_and_query_seconds':queryseconds,'aggregation_evaluation_and_export_seconds':time.perf_counter()-started,'predictions_sha256':sha(p),'caveat':'All grid candidates evaluated on development validation; selected scores are tuned estimates, not official test performance. k=1 rows are identical controls.'}
 (dest/'metrics.json').write_text(json.dumps(report,indent=2))
 # Verify exported scores and split membership before generating the display artifacts.
 with p.open(newline='') as f:exported=list(csv.DictReader(f))
 for result in rows:
  selected=[r for r in exported if r['configuration']==result['name']];assert [r['id'] for r in selected]==[data['split'][i]['id'] for i in data['vi']]
  e=np.array([float(r['error_km']) for r in selected]);assert np.isclose(e.mean(),result['mean_km']) and np.isclose(np.median(e),result['median_km'])
  for r in selected:
   if r['selected_training_id']:assert r['selected_training_id'] in {data['split'][i]['id'] for i in data['ti']}
 (dest/'verification.json').write_text(json.dumps({'passed':True,'checks':['frozen split and embedding provenance unchanged','reference index contains retained training only','k=1 controls reproduce original baseline','all candidates use identical 2000 validation IDs','exported metrics recompute from predictions','medoid predictions reference retained training points']},indent=2))
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
 labels={'uniform_projected_mean':'Uniform coordinate mean','inverse_distance_projected_mean':'Distance-weighted mean','inverse_distance_geographic_medoid':'Distance-weighted medoid'}
 for method in CONFIG['aggregations']:
  selected=[r for r in rows if r['aggregation']==method]
  for ax,key,title in zip(axes,['median_km','mean_km','within_25_km'],['Median error (km)','Mean error (km)','Within 25 km (%)']):
   ax.plot([r['k'] for r in selected],[r[key]*(100 if key=='within_25_km' else 1) for r in selected],marker='o',label=labels[method]);ax.set(xlabel='Number of neighbors k',title=title);ax.set_xticks(CONFIG['neighbors']);ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('Nearest-neighbor sweep · original ResNet18 · frozen split v1',fontsize=15);fig.savefig(dest/'sweep.png',dpi=180)
 text='''# Nearest-neighbor k and aggregation sweep

Same original frozen ResNet18 embeddings, retained training reference set (6,396), and 2,000 frozen validation photos. No new encoder, images or official-test evaluation.

Predeclared k values: 1, 3, 5, 10, 20. Compare uniform coordinate averaging, inverse-cosine-distance weighted averaging (both in AEQD kilometers), and a weighted geographic medoid: an actual retrieved point minimizing weighted geographic distances to its peers. Medoid ties choose the earliest retrieved point. Zero-distance matches receive exclusive weight when present.

Primary selection remains validation median error, consistent with earlier experiments. Best mean-error configuration is also shown because these objectives may favor different candidates. Scores are validation-tuned estimates; comparing 15 rows (three identical k=1 controls) does not constitute independent test evaluation.

| k | Aggregation | Median km | Mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---|---:|---:|---:|---:|---:|
'''
 for x in rows:text+=f"| {x['k']} | {labels[x['aggregation']]} | {x['median_km']:.1f} | {x['mean_km']:.1f} | {x['within_25_km']:.2%} | {x['within_50_km']:.2%} | {x['within_100_km']:.2%} |\n"
 text+=f"\nSelected by median: **{best['name']}**, median {best['median_km']:.1f} km / mean {best['mean_km']:.1f} km. Best by mean: **{meanbest['name']}**, median {meanbest['median_km']:.1f} km / mean {meanbest['mean_km']:.1f} km.\n\n![Sweep curves](sweep.png)\n\nAveraging may reduce large misses while sacrificing close matches, or move predictions between distinct geographic modes. The medoid always returns a retrieved training point but is not guaranteed to identify the correct geographic group. Judge mean, median and close-match rates together.\n\nArtifacts: `config.json`, `metrics.json`, `validation_predictions.csv` (all 30,000 predictions), `verification.json`. The index/selection is saved in `../../data/models/knn_sweep_v1.joblib`; retrieved row IDs/distances in `../../data/embeddings/knn_sweep_v1_neighbors.npz`. Original baseline and neural experiment artifacts are preserved.\n\nRun explicitly from the workspace root: `project/.venv/bin/python project/scripts/knn_sweep.py`. Completed result directories are protected against overwrite. Notebook Run All remains read-only.\n"
 (dest/'README.md').write_text(text);print('SELECTED',json.dumps(best));print('BEST MEAN',json.dumps(meanbest))
if __name__=='__main__':main()
