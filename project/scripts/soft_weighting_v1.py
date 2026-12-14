"""Fixed validation sweep: cosine similarity plus lambda*log(area probability)."""
import json,time
from datetime import datetime,timezone
import numpy as np,joblib
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,load_data,read_csv,sha,metrics,geographic_errors
from knn_sweep import weights
D=ROOT/'results/soft_weighting_v1';D.mkdir(exist_ok=True)
if (D/'metrics.json').exists():raise FileExistsError('Preserve completed run')
config={'lambdas':[0,.005,.01,.02,.05,.1,.2], 'score':'cosine_similarity + lambda * log(max(P(training_area | query), 1e-12))','probability_floor':1e-12,'k':5,'aggregation':'same inverse ORIGINAL cosine-distance weighted geographic medoid; soft score changes neighbour ranking only','classifier':'reuse saved expanded K60 StandardScaler+LogisticRegression C1; no refit or calibration','training_images':26396,'validation_images':2000,'selection':'lowest development validation median km, first lambda wins exact ties; compare selected soft candidate against unchanged hard gate','control':'lambda0 is unrestricted k5 weighted medoid; also reproduce existing hard top3 k5 baseline','evaluation':'original development validation only; fresh holdout and official test not scored','model_sha256':sha(ROOT/'data/models/expansion_v2_26396.joblib'),'expansion_protocol_sha256':sha(ROOT/'results/data_expansion_v2/protocol.json')}
p=D/'protocol.json'
if p.exists():assert json.loads(p.read_text())['config']==config
else:p.write_text(json.dumps({'declared_utc':datetime.now(timezone.utc).isoformat(),'config':config},indent=2))
d=load_data();rows=read_csv(ROOT/'results/data_expansion_v2/additional_training.csv');ep=ROOT/'data/embeddings/expansion_v2_streetclip.npy';op=ROOT/'data/embeddings/pilot_streetclip.npy'
assert sha(ep)==json.loads((ROOT/'results/data_expansion_v2/extraction.json').read_text())['embedding_sha256']
assert sha(op)==json.loads((ROOT/'results/streetclip_v1/extraction.json').read_text())['embedding_sha256']
assert sha(ROOT/'results/data_expansion_v2/additional_training.csv')==json.loads((ROOT/'results/data_expansion_v2/protocol.json').read_text())['additional_training_sha256']
old=np.load(op);xt=np.concatenate([old[d['ti']],np.load(ep)]).astype(float);xv=old[d['vi']].astype(float)
ll=np.concatenate([d['ll'][d['ti']],np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])]);true=d['ll'][d['vi']]
pkg=joblib.load(ROOT/'data/models/expansion_v2_26396.joblib');labels=pkg['training_labels'];clf=pkg['classifier'];assert len(labels)==26396
start=time.perf_counter();scores=[];preds=[];refs=[];dists=[]
def predict(indices,cosine):
 r=np.radians(ll[indices]);a=np.sin((r[:,:,None,0]-r[:,None,:,0])/2)**2+np.cos(r[:,:,None,0])*np.cos(r[:,None,:,0])*np.sin((r[:,:,None,1]-r[:,None,:,1])/2)**2
 pair=2*6371.0088*np.arcsin(np.sqrt(np.clip(a,0,1)));choice=np.argmin((pair*weights(cosine)[:,None,:]).sum(axis=2),axis=1);return ll[indices[np.arange(len(indices)),choice]]
def neighbors(cost):
 ix=np.argpartition(cost,19,axis=1)[:,:20];order=np.argsort(np.take_along_axis(cost,ix,axis=1),axis=1,kind='stable');return np.take_along_axis(ix,order,axis=1)[:,:5]
with threadpool_limits(limits=6):
 dist=np.maximum(cosine_distances(xv,xt),0);prob=clf.predict_proba(xv);class_index={c:i for i,c in enumerate(clf.classes_)};cols=np.array([class_index[c] for c in labels]);logp=np.log(np.maximum(prob[:,cols],1e-12))
 ranked=clf.classes_[np.argsort(-prob,axis=1,kind='stable')];allowed=(labels[None,:,None]==ranked[:,:3][:,None,:]).any(axis=2)
 hi=neighbors(np.where(allowed,dist,np.inf));hd=np.take_along_axis(dist,hi,axis=1);hard=predict(hi,hd)
 prior=np.load(ROOT/'results/data_expansion_v2/validation_predictions.npz')['26396_hybrid'];assert np.allclose(hard,prior,rtol=0,atol=1e-10)
 hardscore={'name':'hard_top3_k5',**metrics(geographic_errors(true,hard))}
 for strength in config['lambdas']:
  # Minimizing distance-lambda*logp equals maximizing similarity+lambda*logp.
  cost=dist-strength*logp;ix=neighbors(cost);cd=np.take_along_axis(dist,ix,axis=1);pred=predict(ix,cd)
  score={'lambda':strength,**metrics(geographic_errors(true,pred))};scores.append(score);preds.append(pred);refs.append(ix);dists.append(cd);print(json.dumps(score),flush=True)
 best=min(scores,key=lambda s:s['median_km']);bi=scores.index(best)
 np.savez_compressed(D/'validation_predictions.npz',lambdas=np.array(config['lambdas']),predicted_latlon=np.array(preds),neighbor_training_rows=np.array(refs),neighbor_cosine_distances=np.array(dists),hard_prediction=hard,hard_neighbors=hi,validation_pilot_rows=d['vi'])
 np.save(D/'validation_area_probabilities.npy',prob)
 joblib.dump({'area_model':pkg,'soft_weighting':config,'selected_lambda':best['lambda'],'training_ids':[d['split'][i]['id'] for i in d['ti']]+[r['id'] for r in rows],'protocol_sha256':sha(p)},ROOT/'data/models/soft_weighting_v1.joblib')
 result={'completed_utc':datetime.now(timezone.utc).isoformat(),'config':config,'protocol_sha256':sha(p),'scores':scores,'selected_by_median':best,'hard_baseline':hardscore,'hard_baseline_predictions_reproduced':True,'elapsed_seconds':time.perf_counter()-start,'selected_beats_hard_median':best['median_km']<hardscore['median_km'],'caveats':['Seven lambda choices selected on reused development validation; no new independent test result.','Area probabilities are uncalibrated; lambda depends on the specified log-probability scale.','Repeated training sequences and unknown external encoder pretraining overlap remain.']}
 (D/'metrics.json').write_text(json.dumps(result,indent=2));print('SELECTED',json.dumps(best),flush=True)
