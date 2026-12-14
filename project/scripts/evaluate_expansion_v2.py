"""Predeclared nested data-size comparison; development validation only."""
import json,time,warnings
import numpy as np,joblib
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from pyproj import CRS,Transformer
from experiment_utils import ROOT,load_data,read_csv,sha,metrics,geographic_errors
from knn_sweep import weights
D=ROOT/'results/data_expansion_v2';protocol=json.loads((D/'protocol.json').read_text())
if (D/'metrics.json').exists():raise FileExistsError('Completed comparison already exists')
d=load_data();rows=read_csv(D/'additional_training.csv');assert sha(D/'additional_training.csv')==protocol['additional_training_sha256']
ex=json.loads((D/'extraction.json').read_text());ep=ROOT/'data/embeddings/expansion_v2_streetclip.npy';assert sha(ep)==ex['embedding_sha256']
assert sha(ROOT/'data/embeddings/pilot_streetclip.npy')==json.loads((ROOT/'results/streetclip_v1/extraction.json').read_text())['embedding_sha256']
old=np.load(ROOT/'data/embeddings/pilot_streetclip.npy');extra=np.load(ep);xt=np.concatenate([old[d['ti']],extra]).astype(float);xv=old[d['vi']].astype(float)
ll=np.concatenate([d['ll'][d['ti']],np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])]);true=d['ll'][d['vi']]
forward=Transformer.from_crs('EPSG:4326',CRS.from_proj4(d['provenance']['projection']),always_xy=True);xy=np.column_stack(forward.transform(ll[:,1],ll[:,0]))/1000
allresults=[];start=time.perf_counter();preds={}
def medoid(ref,dist):
 w=weights(dist);r=np.radians(ll[ref]);a=np.sin((r[:,:,None,0]-r[:,None,:,0])/2)**2+np.cos(r[:,:,None,0])*np.cos(r[:,None,:,0])*np.sin((r[:,:,None,1]-r[:,None,:,1])/2)**2
 pair=2*6371.0088*np.arcsin(np.sqrt(np.clip(a,0,1)));choice=np.argmin((pair*w[:,None,:]).sum(axis=2),axis=1);return ll[ref[np.arange(len(ref)),choice]]
with threadpool_limits(limits=6):
 for n in protocol['training_sizes']:
  t=time.perf_counter();x=xt[:n]
  if n==6396:pkg=joblib.load(ROOT/'data/models/hybrid_geolocation_v1.joblib')['models'][60];cluster=pkg['clusterer'];clf=pkg['classifier'];labels=pkg['training_labels']
  else:
   cluster=KMeans(n_clusters=60,n_init=10,random_state=20261211).fit(xy[:n]);labels=cluster.labels_
   clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=20261211))
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always',ConvergenceWarning);clf.fit(x,labels)
   assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),'Classifier did not converge'
  proba=clf.predict_proba(xv);ranked=clf.classes_[np.argsort(-proba,axis=1,kind='stable')];allowed=(labels[None,:,None]==ranked[:,:3][:,None,:]).any(axis=2)
  distances=np.maximum(cosine_distances(xv,x),0);restricted=np.where(allowed,distances,np.inf);assert (allowed.sum(axis=1)>=20).all()
  refs=np.argpartition(restricted,19,axis=1)[:,:20];ds=np.take_along_axis(restricted,refs,axis=1);order=np.argsort(ds,axis=1,kind='stable');refs=np.take_along_axis(refs,order,axis=1);ds=np.take_along_axis(ds,order,axis=1)
  hybrid=medoid(refs[:,:5],ds[:,:5]);del restricted,allowed
  # Match the original unrestricted baseline's neighbour ordering.
  nn=NearestNeighbors(n_neighbors=20,metric='cosine',algorithm='brute',n_jobs=1).fit(x);nd,ni=nn.kneighbors(xv);nd=np.maximum(nd,0)
  for name,pred in [('hybrid',hybrid),('streetclip_1nn',ll[ni[:,0]]),('streetclip_k10_medoid',medoid(ni[:,:10],nd[:,:10]))]:
   score={'training_images':n,'method':name,**metrics(geographic_errors(true,pred))};allresults.append(score);preds[f'{n}_{name}']=pred;print(json.dumps(score),flush=True)
  if n==6396:
   prior=json.loads((ROOT/'results/hybrid_geolocation_v1/metrics.json').read_text())['selected_by_median'];assert abs(allresults[-3]['median_km']-prior['median_km'])<1e-8
  val_labels=cluster.predict(np.column_stack(forward.transform(true[:,1],true[:,0]))/1000)
  diagnostic={'top1_area_accuracy':float(np.mean(ranked[:,0]==val_labels)),'top3_area_recall':float(np.mean((ranked[:,:3]==val_labels[:,None]).any(axis=1))),'training_area_accuracy':float(np.mean(clf.predict(x)==labels)),'elapsed_seconds':time.perf_counter()-t}
  (D/f'area_diagnostics_{n}.json').write_text(json.dumps(diagnostic,indent=2));joblib.dump({'clusterer':cluster,'classifier':clf,'training_labels':labels,'training_images':n,'protocol_sha256':sha(D/'protocol.json')},ROOT/f'data/models/expansion_v2_{n}.joblib')
  (D/'comparison_progress.json').write_text(json.dumps(allresults,indent=2));del distances
np.savez_compressed(D/'validation_predictions.npz',**preds)
report={'protocol_sha256':sha(D/'protocol.json'),'scores':allresults,'elapsed_seconds':time.perf_counter()-start,'evaluation':'original 2000-image development validation only; fresh1000 holdout and official test not scored','baseline_reproduction_passed':True,'caveats':protocol['limitations']}
(D/'metrics.json').write_text(json.dumps(report,indent=2));print('COMPARISON COMPLETE',flush=True)
