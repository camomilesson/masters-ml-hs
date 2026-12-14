"""Same frozen split, eight ridge alphas, and all 15 kNN configurations for StreetCLIP."""
import csv,json,time
from datetime import datetime,timezone
import joblib,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,load_data,sha,summarize,write_predictions,geographic_errors,metrics
from knn_sweep import weights
DEST=ROOT/'results/streetclip_v1'
CONFIG={'alphas':[0.01,0.1,1.0,10.0,100.0,1000.0,10000.0,100000.0],'neighbors':[1,3,5,10,20],'aggregations':['uniform_projected_mean','inverse_distance_projected_mean','inverse_distance_geographic_medoid'],'nearest_neighbor_metric':'cosine','ridge_scaling':'StandardScaler on retained training only','coordinate_outputs':'same AEQD kilometers for means/regression, raw training GPS for medoids','primary_selection':'minimum validation median km; first grid candidate wins exact ties','secondary_selection':'also report minimum kNN mean km','threads':6}

def main():
 if (DEST/'metrics.json').exists():raise FileExistsError('Preserve completed StreetCLIP result; use a new version for follow-ups.')
 configpath=DEST/'evaluation_config.json'
 if configpath.exists():assert json.loads(configpath.read_text())==CONFIG
 else:configpath.write_text(json.dumps(CONFIG,indent=2))
 data=load_data();extraction=json.loads((DEST/'extraction.json').read_text());path=ROOT/'data/embeddings/pilot_streetclip.npy'
 assert sha(path)==extraction['embedding_sha256'] and sha(ROOT/'audit/pilot_manifest.csv')==extraction['manifest_sha256']
 with (ROOT/'data/embeddings/pilot_streetclip_ids.csv').open() as f:ids=list(csv.DictReader(f))
 assert [r['id'] for r in ids]==[r['id'] for r in data['split']]
 X=np.load(path,mmap_mode='r');assert X.shape==(10000,768) and np.isfinite(X).all() and np.all(np.linalg.norm(X,axis=1)>0)
 data['Xtrain']=np.array(X[data['ti']],dtype=np.float64);data['Xval']=np.array(X[data['vi']],dtype=np.float64)
 data['provenance']['embedding_sha256']=extraction['embedding_sha256'];data['provenance']['encoder']='geolocal/StreetCLIP';data['provenance']['encoder_revision']=extraction['model']['revision']
 ridgegrid=[];best=None;started=time.perf_counter()
 with threadpool_limits(limits=6):
  for alpha in CONFIG['alphas']:
   t=time.perf_counter();model=make_pipeline(StandardScaler(),Ridge(alpha=alpha,fit_intercept=True,solver='cholesky')).fit(data['Xtrain'],data['ytrain']);fit=time.perf_counter()-t
   pt=data['unproject'](model.predict(data['Xtrain']));pv=data['unproject'](model.predict(data['Xval']));scores={'alpha':alpha,**summarize(data,pt,pv),'fit_seconds':fit};ridgegrid.append(scores)
   print('StreetCLIP ridge',alpha,'train median',round(scores['train']['median_km'],1),'val median',round(scores['validation']['median_km'],1),flush=True)
   if best is None or scores['validation']['median_km']<best['scores']['validation']['median_km']:best={'scores':scores,'model':model,'pt':pt,'pv':pv}
  t=time.perf_counter();index=NearestNeighbors(n_neighbors=20,metric='cosine',algorithm='brute',n_jobs=1).fit(data['Xtrain']);distance,local=index.kneighbors(data['Xval']);queryseconds=time.perf_counter()-t
 distance=np.maximum(distance,0);neighbors=data['ti'][local];assert all(data['split'][i]['split']=='train' for i in neighbors.ravel())
 candidates=[];predictions={};references={}
 for k in CONFIG['neighbors']:
  w=weights(distance[:,:k]);ll=data['ll'][neighbors[:,:k]];xy=data['ytrain'][local[:,:k]];rad=np.radians(ll)
  hav=np.sin((rad[:,:,None,0]-rad[:,None,:,0])/2)**2+np.cos(rad[:,:,None,0])*np.cos(rad[:,None,:,0])*np.sin((rad[:,:,None,1]-rad[:,None,:,1])/2)**2
  pairwise=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)));choice=np.argmin((pairwise*w[:,None,:]).sum(axis=2),axis=1)
  for method in CONFIG['aggregations']:
   name=f'k{k}_{method}'
   if method=='uniform_projected_mean':pred=data['unproject'](xy.mean(axis=1));ref=['']*len(pred)
   elif method=='inverse_distance_projected_mean':pred=data['unproject']((xy*w[:,:,None]).sum(axis=1));ref=['']*len(pred)
   else:
    selected=neighbors[np.arange(len(neighbors)),choice];pred=data['ll'][selected].copy();ref=[data['split'][i]['id'] for i in selected]
   scores={'name':name,'k':k,'aggregation':method,**metrics(geographic_errors(data['ll'][data['vi']],pred))};candidates.append(scores);predictions[name]=pred;references[name]=ref
   print('StreetCLIP',name,'median',round(scores['median_km'],1),'mean',round(scores['mean_km'],1),'within25',round(scores['within_25_km']*100,1),flush=True)
 selected_knn=min(candidates,key=lambda x:x['median_km']);meanbest=min(candidates,key=lambda x:x['mean_km'])
 (DEST/'ridge').mkdir(exist_ok=True);ridgechecksum=write_predictions(DEST/'ridge',data,best['pt'],best['pv'])
 p=DEST/'knn_validation_predictions.csv'
 with p.open('w',newline='') as f:
  fields=['configuration','pilot_row','id','region','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for name,pred in predictions.items():
   errors=geographic_errors(data['ll'][data['vi']],pred)
   for j,i in enumerate(data['vi']):writer.writerow({'configuration':name,'pilot_row':int(i),'id':data['split'][i]['id'],'region':data['split'][i]['region'],'true_latitude':data['ll'][i,0],'true_longitude':data['ll'][i,1],'pred_latitude':pred[j,0],'pred_longitude':pred[j,1],'error_km':errors[j],'selected_training_id':references[name][j]})
 joblib.dump({'neighbor_index':index,'training_pilot_rows':data['ti'],'selected_by_median':selected_knn,'best_by_mean':meanbest,'provenance':data['provenance'],'configuration':CONFIG},ROOT/'data/models/streetclip_knn_v1.joblib')
 joblib.dump({'model':best['model'],'projection':data['provenance']['projection'],'selected_alpha':best['scores']['alpha'],'provenance':data['provenance']},ROOT/'data/models/streetclip_ridge_v1.joblib')
 np.savez(ROOT/'data/embeddings/streetclip_knn_neighbors.npz',training_pilot_rows=neighbors,cosine_distances=distance,validation_pilot_rows=data['vi'])
 report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'ridge_grid':ridgegrid,'selected_ridge':best['scores'],'knn_grid':candidates,'selected_knn_by_median':selected_knn,'best_knn_by_mean':meanbest,'knn_index_and_query_seconds':queryseconds,'evaluation_total_seconds':time.perf_counter()-started,'ridge_predictions_sha256':ridgechecksum,'knn_predictions_sha256':sha(p),'caveats':['Development validation selects hyperparameters; no official test evaluation.','StreetCLIP differs in architecture, model size, input resolution and pretraining; not a controlled architecture-only comparison.','Original StreetCLIP pretraining images are unreleased; overlap with our data cannot be independently ruled out.']}
 (DEST/'metrics.json').write_text(json.dumps(report,indent=2));print('SELECTED RIDGE',json.dumps(best['scores']));print('SELECTED KNN',json.dumps(selected_knn));print('BEST MEAN KNN',json.dumps(meanbest))
if __name__=='__main__':main()
