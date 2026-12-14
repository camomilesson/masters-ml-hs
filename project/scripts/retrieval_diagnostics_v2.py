"""Validation-only retrieval diagnosis; coordinates supply oracle diagnostics, never predictions."""
import json,csv
import numpy as np,joblib
from sklearn.metrics.pairwise import cosine_distances,haversine_distances
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,load_data,metrics,sha
D=ROOT/'results/retrieval_diagnostics_v2';D.mkdir(exist_ok=True)
d=load_data();X=np.load(ROOT/'data/embeddings/pilot_streetclip.npy');ti,vi=d['ti'],d['vi']
pkg=joblib.load(ROOT/'data/models/hybrid_geolocation_v1.joblib')['models'][60]
with threadpool_limits(limits=6):
 visual=np.maximum(cosine_distances(X[vi].astype(float),X[ti].astype(float)),0)
 geo=haversine_distances(np.radians(d['ll'][vi]),np.radians(d['ll'][ti]))*6371.0088
 proba=pkg['classifier'].predict_proba(X[vi].astype(float));classes=pkg['classifier'].classes_;ranked=classes[np.argsort(-proba,axis=1,kind='stable')]
 allowed=(pkg['training_labels'][None,:,None]==ranked[:,:3][:,None,:]).any(axis=2)
 order=np.argsort(visual,axis=1,kind='stable')[:,:100]
 gated=np.argsort(np.where(allowed,visual,np.inf),axis=1,kind='stable')[:,:100]
 out={'validation_images':len(vi),'training_images':len(ti),'split_sha256':sha(ROOT/'audit/split_v1.csv'),'purpose':'Diagnostic oracle: uses validation truth to measure candidate quality; not achievable prediction scores or a model selection sweep.','nearest_geographic_reference':metrics(geo.min(axis=1)),'retrieval':{}}
 for name,ix in [('unrestricted',order),('top3_area_gate',gated)]:
  out['retrieval'][name]={}
  for k in [1,5,20,50,100]:
   best=np.take_along_axis(geo,ix[:,:k],axis=1).min(axis=1)
   out['retrieval'][name][str(k)]=metrics(best)
 out['gate']={}
 for radius in [25,50,100]:
  close=geo<=radius;exists=close.any(axis=1);retained=(close&allowed).any(axis=1)
  out['gate'][f'within_{radius}_km']={'reference_available_fraction':float(exists.mean()),'gate_keeps_any_fraction':float(retained.mean()),'all_close_references_removed_fraction_among_available':float((exists&~retained).sum()/exists.sum())}
 (D/'metrics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
