"""Train-only geographic clustering, area classification, then gated cosine retrieval."""
import csv,json,time,warnings
from datetime import datetime,timezone
import numpy as np,joblib
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_distances
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from pyproj import CRS,Transformer
from experiment_utils import ROOT,load_data,initialize,sha,geographic_errors,metrics
from knn_sweep import weights
DEST=ROOT/'results/hybrid_geolocation_v1'
CONFIG={'seed':20261211,'clusters':[30,60],'clustering':'KMeans on retained-training AEQD coordinates only; n_init=10','classifier':'train-only StandardScaler + multinomial LogisticRegression, C=1, lbfgs, max_iter=1000, tol=1e-4; no classifier hyperparameter sweep','top_areas':[1,3],'neighbors':[1,3,5,10,20],'aggregations':['uniform_projected_mean','inverse_distance_projected_mean','inverse_distance_geographic_medoid'],'gating':'union of top predicted areas; no probability reranking within union','distance':'cosine on original projected StreetCLIP embeddings','small_pools':'effective k=min(requested k, eligible candidates); no outside-area fallback','primary_selection':'minimum validation median km, first grid candidate wins exact ties','secondary_summary':'also report lowest validation mean km','threads':6}

def main():
 initialize(DEST,CONFIG);data=load_data();street=json.loads((ROOT/'results/streetclip_v1/metrics.json').read_text());ex=json.loads((ROOT/'results/streetclip_v1/extraction.json').read_text());path=ROOT/'data/embeddings/pilot_streetclip.npy'
 assert sha(path)==ex['embedding_sha256']==street['provenance']['embedding_sha256']
 with (ROOT/'data/embeddings/pilot_streetclip_ids.csv').open() as f:ids=list(csv.DictReader(f))
 assert [r['id'] for r in ids]==[r['id'] for r in data['split']]
 X=np.load(path,mmap_mode='r');xt=np.array(X[data['ti']],dtype=np.float64);xv=np.array(X[data['vi']],dtype=np.float64);assert xt.shape==(6396,768) and xv.shape==(2000,768)
 data['provenance']=street['provenance'];forward=Transformer.from_crs('EPSG:4326',CRS.from_proj4(data['provenance']['projection']),always_xy=True)
 valxy=np.column_stack(forward.transform(data['ll'][data['vi'],1],data['ll'][data['vi'],0]))/1000
 allscores=[];allpred=[];allerrors=[];allrefs=[];areadiagnostics={};gatediagnostics={};saved={};neighborcache={};started=time.perf_counter()
 with threadpool_limits(limits=6):
  distances=np.maximum(cosine_distances(xv,xt),0);assert distances.shape==(2000,6396)
  for n in CONFIG['clusters']:
   t=time.perf_counter();cluster=KMeans(n_clusters=n,n_init=10,random_state=CONFIG['seed']).fit(data['ytrain']);labels=cluster.labels_;val_labels=cluster.predict(valxy)
   clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=CONFIG['seed']))
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always',ConvergenceWarning);clf.fit(xt,labels)
   assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),'Classifier failed to converge; resolve before comparing scores'
   proba=clf.predict_proba(xv);classes=clf.named_steps['logisticregression'].classes_;ranked=classes[np.argsort(-proba,axis=1,kind='stable')];trainpred=clf.predict(xt)
   centroid=data['unproject'](cluster.cluster_centers_[ranked[:,0]]);centroid_scores=metrics(geographic_errors(data['ll'][data['vi']],centroid));counts=np.bincount(labels,minlength=n)
   areadiagnostics[str(n)]={'training_images':len(labels),'validation_images':len(val_labels),'train_area_accuracy':float(np.mean(trainpred==labels)),'validation_top1_area_accuracy':float(np.mean(ranked[:,0]==val_labels)),'validation_top3_area_recall':float(np.mean((ranked[:,:3]==val_labels[:,None]).any(axis=1))),'class_sizes':counts.tolist(),'min_class_size':int(counts.min()),'max_class_size':int(counts.max()),'fit_and_classification_seconds':time.perf_counter()-t,'classifier_iterations':int(clf.named_steps['logisticregression'].n_iter_.max()),'centroid_only_validation':centroid_scores}
   print('Areas',n,'train accuracy',round(areadiagnostics[str(n)]['train_area_accuracy'],3),'val top1',round(areadiagnostics[str(n)]['validation_top1_area_accuracy'],3),'val top3',round(areadiagnostics[str(n)]['validation_top3_area_recall'],3),flush=True)
   saved[n]={'clusterer':cluster,'classifier':clf,'training_labels':labels,'training_pilot_rows':data['ti']}
   neighborcache[f'clusters{n}_train_labels']=labels;neighborcache[f'clusters{n}_validation_diagnostic_labels']=val_labels;neighborcache[f'clusters{n}_validation_probabilities']=proba
   for top in CONFIG['top_areas']:
    allowed=(labels[None,:,None]==ranked[:,:top][:,None,:]).any(axis=2);pool_sizes=allowed.sum(axis=1);assert pool_sizes.min()>0
    restricted=np.where(allowed,distances,np.inf);local=np.argpartition(restricted,19,axis=1)[:,:20]
    local_dist=np.take_along_axis(restricted,local,axis=1);order=np.argsort(local_dist,axis=1,kind='stable');local=np.take_along_axis(local,order,axis=1);local_dist=np.take_along_axis(local_dist,order,axis=1)
    valid=np.isfinite(local_dist);assert np.all(allowed[np.arange(2000)[:,None],local][valid])
    neighbors=data['ti'][local];key=f'clusters{n}_top{top}';neighborcache[key+'_rows']=neighbors;neighborcache[key+'_distances']=local_dist
    gatediagnostics[key]={'pool_min':int(pool_sizes.min()),'pool_median':float(np.median(pool_sizes)),'pool_max':int(pool_sizes.max()),'validation_true_area_in_gate':float(np.mean((ranked[:,:top]==val_labels[:,None]).any(axis=1))),'original_1nn_retained_fraction':float(np.mean(allowed[np.arange(2000),np.argmin(distances,axis=1)]))}
    for k in CONFIG['neighbors']:
     d=local_dist[:,:k];available=valid[:,:k];w=weights(d);ll=data['ll'][neighbors[:,:k]];xy=data['ytrain'][local[:,:k]];rad=np.radians(ll)
     hav=np.sin((rad[:,:,None,0]-rad[:,None,:,0])/2)**2+np.cos(rad[:,:,None,0])*np.cos(rad[:,None,:,0])*np.sin((rad[:,:,None,1]-rad[:,None,:,1])/2)**2
     pairwise=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)));cost=(pairwise*w[:,None,:]).sum(axis=2);cost=np.where(available,cost,np.inf);choice=np.argmin(cost,axis=1)
     for method in CONFIG['aggregations']:
      name=f'{key}_k{k}_{method}';ref=np.full(2000,-1,dtype=np.int32)
      if method=='uniform_projected_mean':pred=data['unproject']((xy*(available/available.sum(axis=1,keepdims=True))[:,:,None]).sum(axis=1))
      elif method=='inverse_distance_projected_mean':pred=data['unproject']((xy*w[:,:,None]).sum(axis=1))
      else:
       assert np.all(available[np.arange(2000),choice]);ref=neighbors[np.arange(2000),choice].astype(np.int32);pred=data['ll'][ref].copy()
      errors=geographic_errors(data['ll'][data['vi']],pred);score={'name':name,'clusters':n,'top_areas':top,'k':k,'aggregation':method,'queries_with_effective_k_reduced':int((pool_sizes<k).sum()),**metrics(errors)}
      allscores.append(score);allpred.append(pred);allerrors.append(errors);allrefs.append(ref)
    sub=[r for r in allscores if r['clusters']==n and r['top_areas']==top];best=min(sub,key=lambda x:x['median_km']);bm=min(sub,key=lambda x:x['mean_km']);print(key,'best median',round(best['median_km'],1),'best mean',round(bm['mean_km'],1),flush=True)
 best=min(allscores,key=lambda x:x['median_km']);meanbest=min(allscores,key=lambda x:x['mean_km']);names=np.array([r['name'] for r in allscores])
 archive=DEST/'candidate_predictions.npz';np.savez_compressed(archive,configuration_names=names,predicted_latlon=np.array(allpred),error_km=np.array(allerrors),selected_training_pilot_rows=np.array(allrefs),validation_pilot_rows=data['vi'])
 np.savez_compressed(ROOT/'data/embeddings/hybrid_geolocation_v1_neighbors.npz',**neighborcache)
 for title,score in [('selected_by_median',best),('best_by_mean',meanbest)]:
  ix=int(np.flatnonzero(names==score['name'])[0]);pred=allpred[ix];refs=allrefs[ix]
  with (DEST/f'{title}_predictions.csv').open('w',newline='') as f:
   fields=['configuration','pilot_row','id','region','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
   for j,i in enumerate(data['vi']):w.writerow({'configuration':score['name'],'pilot_row':int(i),'id':data['split'][i]['id'],'region':data['split'][i]['region'],'true_latitude':data['ll'][i,0],'true_longitude':data['ll'][i,1],'pred_latitude':pred[j,0],'pred_longitude':pred[j,1],'error_km':allerrors[ix][j],'selected_training_id':'' if refs[j]<0 else data['split'][refs[j]]['id']})
 joblib.dump({'models':saved,'configuration':CONFIG,'provenance':data['provenance'],'selected_by_median':best,'best_by_mean':meanbest},ROOT/'data/models/hybrid_geolocation_v1.joblib')
 report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'area_classification':areadiagnostics,'gate_diagnostics':gatediagnostics,'grid_results':allscores,'selected_by_median':best,'best_by_mean':meanbest,'total_seconds':time.perf_counter()-started,'candidate_archive_sha256':sha(archive),'unrestricted_references':{'selected_by_median':street['selected_knn_by_median'],'best_by_mean':street['best_knn_by_mean']},'caveats':['Development validation selects among 60 candidates; no independent test evaluation.','True validation coordinates assign diagnostic nearest-center labels only; they never choose retrieval gates.','Prediction areas differ from validation blocks; the frozen image split is unchanged.','StreetCLIP pretraining overlap remains unknown.']}
 (DEST/'metrics.json').write_text(json.dumps(report,indent=2));print('SELECTED MEDIAN',json.dumps(best));print('BEST MEAN',json.dumps(meanbest))
if __name__=='__main__':main()
