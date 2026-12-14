"""One locked official-test evaluation; first reproduce all development predictions."""
import json,csv,time
from datetime import datetime,timezone
import numpy as np,joblib
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors
from pyproj import CRS,Transformer
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,sha,read_csv,geographic_errors,metrics
from knn_sweep import weights
DEST=ROOT/'results/final_test_v1'
def medoid(points,distance):
 w=weights(np.maximum(distance,0));rad=np.radians(points)
 h=np.sin((rad[:,:,None,0]-rad[:,None,:,0])/2)**2+np.cos(rad[:,:,None,0])*np.cos(rad[:,None,:,0])*np.sin((rad[:,:,None,1]-rad[:,None,:,1])/2)**2
 d=2*6371.0088*np.arcsin(np.sqrt(np.clip(h,0,1)));choice=np.argmin((d*w[:,None,:]).sum(axis=2),axis=1)
 return choice

def predict_locked(features,pkg):
 clf=pkg['classifier'];proba=clf.predict_proba(features);ranked=clf.named_steps['logisticregression'].classes_[np.argsort(-proba,axis=1,kind='stable')];gate=ranked[:,:3]
 distances=np.maximum(cosine_distances(features,pkg['training_features']),0);allowed=(pkg['training_labels'][None,:,None]==gate[:,None,:]).any(axis=2);assert allowed.sum(axis=1).min()>=20
 restricted=np.where(allowed,distances,np.inf);local=np.argpartition(restricted,19,axis=1)[:,:20];d=np.take_along_axis(restricted,local,axis=1);order=np.argsort(d,axis=1,kind='stable');local=np.take_along_axis(local,order,axis=1);d=np.take_along_axis(d,order,axis=1)
 points=pkg['training_latlon'][local[:,:5]];choice=medoid(points,d[:,:5]);hybrid_ref=local[np.arange(len(features)),choice];assert np.all(allowed[np.arange(len(features)),hybrid_ref])
 # Reconstruct a read-only reference index from fixed features; no learned parameters refitted.
 index=NearestNeighbors(n_neighbors=20,metric='cosine',algorithm='brute',n_jobs=1).fit(pkg['training_features']);nd,ni=index.kneighbors(features)
 choice=medoid(pkg['training_latlon'][ni[:,:10]],nd[:,:10]);medoid_ref=ni[np.arange(len(features)),choice]
 refs={'locked_hybrid':hybrid_ref,'streetclip_1nn':ni[:,0],'streetclip_k10_medoid':medoid_ref}
 return {name:pkg['training_latlon'][ref].copy() for name,ref in refs.items()},refs,gate,proba

def sample_metrics(errors):
 return {'median_km':float(np.median(errors)),'mean_km':float(np.mean(errors)),**{f'within_{d}_km':float(np.mean(errors<=d)) for d in (25,50,100)}}
def main():
 if (DEST/'metrics.json').exists():raise FileExistsError('Preserve completed official-test results; do not silently repeat selection.')
 protocol=json.loads((DEST/'protocol.json').read_text());analysis=json.loads((DEST/'analysis_plan.json').read_text());assert analysis['protocol_sha256']==sha(DEST/'protocol.json')
 modelpath=ROOT/protocol['model_path'];assert sha(modelpath)==protocol['model_sha256'];pkg=joblib.load(modelpath);manifest=DEST/'test_manifest.csv';assert sha(manifest)==protocol['test_manifest_sha256'];rows=read_csv(manifest)
 extraction=json.loads((DEST/'extraction.json').read_text());featurespath=ROOT/'data/embeddings/test_streetclip.npy';assert sha(featurespath)==extraction['embedding_sha256']
 assert extraction['protocol_sha256']==sha(DEST/'protocol.json') and extraction['encoder_revision']==protocol['encoder_configuration']['revision']
 assert [r['id'] for r in read_csv(ROOT/'data/embeddings/test_streetclip_ids.csv')]==[r['id'] for r in rows]
 testX=np.array(np.load(featurespath,mmap_mode='r'),dtype=np.float64);assert testX.shape==(1816,768) and np.isfinite(testX).all()
 split=read_csv(ROOT/'audit/split_v1.csv');vi=np.array([i for i,r in enumerate(split) if r['split']=='validation']);pilot=np.load(ROOT/'data/embeddings/pilot_streetclip.npy',mmap_mode='r')
 # Reproduce development outputs from the frozen package before producing test scores.
 with threadpool_limits(limits=6):
  control,_,_,_=predict_locked(np.array(pilot[vi],dtype=np.float64),pkg)
  hybrid=read_csv(ROOT/'results/hybrid_geolocation_v1/selected_by_median_predictions.csv');assert [r['id'] for r in hybrid]==[split[i]['id'] for i in vi]
  expected=np.array([[float(r['pred_latitude']),float(r['pred_longitude'])] for r in hybrid]);assert np.allclose(control['locked_hybrid'],expected,rtol=0,atol=1e-8)
  prior=read_csv(ROOT/'results/streetclip_v1/knn_validation_predictions.csv')
  for name,config in [('streetclip_1nn','k1_uniform_projected_mean'),('streetclip_k10_medoid','k10_inverse_distance_geographic_medoid')]:
   selected=[r for r in prior if r['configuration']==config];expected=np.array([[float(r['pred_latitude']),float(r['pred_longitude'])] for r in selected]);assert np.allclose(control[name],expected,atol=1e-8,rtol=0)
  (DEST/'development_reproduction.json').write_text(json.dumps({'passed':True,'validation_images':2000,'methods':['locked_hybrid','streetclip_1nn','streetclip_k10_medoid'],'check':'locked inference reproduces all prior validation coordinates before official-test scoring'},indent=2))
  t=time.perf_counter();prediction,refs,gate,proba=predict_locked(testX,pkg);inference_seconds=time.perf_counter()-t
 truth=np.array([[float(r['latitude']),float(r['longitude'])] for r in rows]);errors={name:geographic_errors(truth,pred) for name,pred in prediction.items()};scores={name:metrics(e) for name,e in errors.items()}
 # Complete-sequence bootstrap, fixed before scoring; all methods share every resample.
 groups={}
 for i,row in enumerate(rows):groups.setdefault(row['sequence'],[]).append(i)
 group_arrays=[np.array(indices) for indices in groups.values()];rng=np.random.default_rng(analysis['seed']);samples={name:[] for name in errors}
 for _ in range(analysis['bootstrap_repetitions']):
  chosen=rng.integers(0,len(group_arrays),size=len(group_arrays));indices=np.concatenate([group_arrays[i] for i in chosen])
  for name,e in errors.items():samples[name].append(sample_metrics(e[indices]))
 intervals={};differences={}
 for name,replicates in samples.items():
  intervals[name]={key:[float(np.percentile([r[key] for r in replicates],2.5)),float(np.percentile([r[key] for r in replicates],97.5))] for key in analysis['metrics']}
 for ref in ('streetclip_1nn','streetclip_k10_medoid'):
  differences[ref]={key:{'point_hybrid_minus_reference':float(scores['locked_hybrid'][key]-scores[ref][key]),'bootstrap_95_percent_interval':[float(np.percentile([a[key]-b[key] for a,b in zip(samples['locked_hybrid'],samples[ref])],p)) for p in (2.5,97.5)]} for key in analysis['metrics']}
 with (DEST/'predictions.csv').open('w',newline='') as f:
  fields=['method','test_row','id','region','sequence','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for name,pred in prediction.items():
   for i,row in enumerate(rows):w.writerow({'method':name,'test_row':i,'id':row['id'],'region':row['region'],'sequence':row['sequence'],'true_latitude':truth[i,0],'true_longitude':truth[i,1],'pred_latitude':pred[i,0],'pred_longitude':pred[i,1],'error_km':errors[name][i],'selected_training_id':pkg['training_ids'][refs[name][i]]})
 forward=Transformer.from_crs('EPSG:4326',CRS.from_proj4(pkg['provenance']['projection']),always_xy=True);testxy=np.column_stack(forward.transform(truth[:,1],truth[:,0]))/1000;diagnostic_labels=pkg['clusterer'].predict(testxy)
 geometry=json.loads((DEST/'geometry_audit.json').read_text());geomrows=read_csv(DEST/'test_geometry.csv');separated=np.array([r['at_least_1km']=='True' for r in geomrows]);assert len(separated)==len(rows)
 report={'scored_utc':datetime.now(timezone.utc).isoformat(),'status':'official test scored once for locked candidate; no model selection from these scores','protocol_sha256':sha(DEST/'protocol.json'),'model_sha256':protocol['model_sha256'],'test_manifest_sha256':protocol['test_manifest_sha256'],'test_embedding_sha256':extraction['embedding_sha256'],'selected_candidate':protocol['selected_candidate'],'test_images':len(rows),'test_capture_sequences':len(groups),'scores':scores,'sequence_group_bootstrap_95_percent_intervals':intervals,'paired_hybrid_minus_reference':differences,'inference_1816_images_seconds':inference_seconds,'inference_timing':'cached features: area classifier + hybrid and two fixed-reference retrieval/aggregation methods together; excludes encoding, I/O, metrics and bootstrap','geometry_audit':geometry,'separated_subset_scores':None if separated.all() else {name:metrics(e[separated]) for name,e in errors.items()},'area_diagnostics':{'test_top1_area_accuracy':float(np.mean(np.argmax(proba,axis=1)==diagnostic_labels)),'test_top3_area_recall':float(np.mean((gate==diagnostic_labels[:,None]).any(axis=1))),'note':'true coordinates used only for diagnostics after prediction'},'regional_scores':{name:{region:metrics(e[np.array([r['region']==region for r in rows])]) for region in sorted({r['region'] for r in rows})} for name,e in errors.items()},'predictions_sha256':sha(DEST/'predictions.csv'),'caveats':['Same locked 6396-row reference; no retraining with validation or excluded images.','Dataset-held-out test, but external StreetCLIP pretraining overlap remains unknown.','Sequence-group bootstrap covers one dependence source; it does not ensure full spatial independence.','Scores do not authorize selecting a new model from test outcomes.']}
 assert sha(modelpath)==protocol['model_sha256'];(DEST/'metrics.json').write_text(json.dumps(report,indent=2))
 for name,s in scores.items():print(name,json.dumps(s),flush=True)
 print('Locked-hybrid 95% intervals:',json.dumps(intervals['locked_hybrid']),flush=True)
if __name__=='__main__':main()
