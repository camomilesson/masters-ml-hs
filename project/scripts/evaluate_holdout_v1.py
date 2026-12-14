"""Frozen three-model inference on reserved holdout; no learning or selection."""
import json,csv,time
from datetime import datetime,timezone
import numpy as np,joblib
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,read_csv,load_data,sha,metrics,geographic_errors
from evaluate_final_test import medoid
D=ROOT/'results/holdout_comparison_v1'
def predict(X,xt,ll,model,strength=None):
 clf=model['classifier'];proba=clf.predict_proba(X);labels=model['training_labels'];dist=np.maximum(cosine_distances(X,xt),0)
 if strength is None:
  ranked=clf.classes_[np.argsort(-proba,axis=1,kind='stable')];allowed=(labels[None,:,None]==ranked[:,:3][:,None,:]).any(axis=2);assert allowed.sum(axis=1).min()>=20;cost=np.where(allowed,dist,np.inf)
 else:
  columns=np.searchsorted(clf.classes_,labels);assert np.array_equal(clf.classes_[columns],labels);cost=dist-strength*np.log(np.maximum(proba[:,columns],1e-12))
 ix=np.argpartition(cost,19,axis=1)[:,:20];order=np.argsort(np.take_along_axis(cost,ix,axis=1),axis=1,kind='stable');ix=np.take_along_axis(ix,order,axis=1)[:,:5];cd=np.take_along_axis(dist,ix,axis=1);choice=medoid(ll[ix],cd);ref=ix[np.arange(len(X)),choice]
 return ll[ref].copy(),ref

def main():
 if (D/'metrics.json').exists():raise FileExistsError('Preserve completed holdout comparison')
 protocol=json.loads((D/'protocol.json').read_text());analysis=protocol['analysis'];names=list(protocol['models']);assert names==['original_hard','expanded_hard','expanded_soft']
 packages={}
 for name,cfg in protocol['models'].items():assert sha(ROOT/cfg['path'])==cfg['sha256'];packages[name]=joblib.load(ROOT/cfg['path'])
 original=packages['original_hard']['models'][60];hard=packages['expanded_hard'];soft=packages['expanded_soft'];assert soft['selected_lambda']==.005
 assert joblib.hash(hard['classifier'])==joblib.hash(soft['area_model']['classifier']);assert np.array_equal(hard['training_labels'],soft['area_model']['training_labels'])
 d=load_data();rows=read_csv(ROOT/'results/data_expansion_v2/additional_training.csv');trainrows=[d['split'][i] for i in d['ti']]+rows;assert np.array_equal(original['training_pilot_rows'],d['ti'])
 for feature in protocol['feature_sources'].values():assert sha(ROOT/feature['path'])==feature['sha256']
 old=np.load(ROOT/protocol['feature_sources']['pilot']['path']);xt=np.concatenate([old[d['ti']],np.load(ROOT/protocol['feature_sources']['additional']['path'])]).astype(float);xv=old[d['vi']].astype(float);ll=np.array([[float(r['latitude']),float(r['longitude'])] for r in trainrows]);assert trainrows and soft['training_ids']==[r['id'] for r in trainrows]
 models={'original_hard':original,'expanded_hard':hard,'expanded_soft':soft['area_model']};ntrain={'original_hard':6396,'expanded_hard':26396,'expanded_soft':26396}
 expected_exp=np.load(ROOT/'results/data_expansion_v2/validation_predictions.npz');expected_soft=np.load(ROOT/'results/soft_weighting_v1/validation_predictions.npz');selected=int(np.flatnonzero(expected_soft['lambdas']==.005)[0]);expected={'original_hard':expected_exp['6396_hybrid'],'expanded_hard':expected_exp['26396_hybrid'],'expanded_soft':expected_soft['predicted_latlon'][selected]}
 with threadpool_limits(limits=6):
  for name in names:
   pred,_=predict(xv,xt[:ntrain[name]],ll[:ntrain[name]],models[name],.005 if name=='expanded_soft' else None);assert np.allclose(pred,expected[name],rtol=0,atol=1e-10)
  (D/'development_reproduction.json').write_text(json.dumps({'passed':True,'models':names,'validation_images':2000,'completed_utc':datetime.now(timezone.utc).isoformat(),'check':'all three frozen pipelines reproduce all original validation coordinates before holdout inference'},indent=2))
  assert sha(D/'holdout_manifest.csv')==protocol['holdout_manifest_sha256'];hold=read_csv(D/'holdout_manifest.csv');ex=json.loads((D/'extraction.json').read_text());fp=ROOT/'data/embeddings/holdout_v1_streetclip.npy';assert ex['protocol_sha256']==sha(D/'protocol.json') and sha(fp)==ex['embedding_sha256'];assert [r['id'] for r in read_csv(ROOT/'data/embeddings/holdout_v1_streetclip_ids.csv')]==[r['id'] for r in hold]
  X=np.load(fp).astype(float);assert X.shape==(1000,768) and np.isfinite(X).all();predictions={};references={};t=time.perf_counter()
  for name in names:predictions[name],references[name]=predict(X,xt[:ntrain[name]],ll[:ntrain[name]],models[name],.005 if name=='expanded_soft' else None)
  inference=time.perf_counter()-t
 # True query coordinates enter only scoring, after all fixed predictions have been made.
 truth=np.array([[float(r['latitude']),float(r['longitude'])] for r in hold]);errors={name:geographic_errors(truth,pred) for name,pred in predictions.items()};scores={name:metrics(e) for name,e in errors.items()}
 assert len({r['sequence'] for r in hold})==1000
 keys=analysis['metrics'];rng=np.random.default_rng(analysis['seed']);boot=np.empty((3,analysis['bootstrap_repetitions'],len(keys)))
 for rep in range(analysis['bootstrap_repetitions']):
  ix=rng.integers(0,1000,1000)
  for j,name in enumerate(names):
   s=metrics(errors[name][ix]);boot[j,rep]=[s[k] for k in keys]
 intervals={name:{k:np.percentile(boot[j,:,ki],[2.5,97.5]).tolist() for ki,k in enumerate(keys)} for j,name in enumerate(names)}
 comparisons={}
 for left,right in [('expanded_soft','expanded_hard'),('expanded_hard','original_hard')]:
  a,b=names.index(left),names.index(right);comparisons[f'{left}_minus_{right}']={k:{'difference':scores[left][k]-scores[right][k],'bootstrap_95_percent_interval':np.percentile(boot[a,:,ki]-boot[b,:,ki],[2.5,97.5]).tolist()} for ki,k in enumerate(keys)}
 np.savez_compressed(D/'predictions.npz',methods=np.array(names),predicted_latlon=np.array([predictions[n] for n in names]),error_km=np.array([errors[n] for n in names]),selected_training_rows=np.array([references[n] for n in names]),bootstrap_metrics=boot,bootstrap_metric_names=np.array(keys))
 with (D/'predictions.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['method','holdout_row','id','region','sequence','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id']);w.writeheader()
  for name in names:
   for i,r in enumerate(hold):w.writerow({'method':name,'holdout_row':i,'id':r['id'],'region':r['region'],'sequence':r['sequence'],'true_latitude':truth[i,0],'true_longitude':truth[i,1],'pred_latitude':predictions[name][i,0],'pred_longitude':predictions[name][i,1],'error_km':errors[name][i],'selected_training_id':trainrows[references[name][i]]['id']})
 result={'scored_utc':datetime.now(timezone.utc).isoformat(),'status':'fixed models scored on reserved holdout; no retuning or selection from outcomes','selected_candidate':'expanded_soft','protocol_sha256':sha(D/'protocol.json'),'images':1000,'unique_sequences':1000,'scores':scores,'bootstrap_95_percent_intervals':intervals,'paired_comparisons':comparisons,'regional_scores':{name:{region:metrics(e[np.array([r['region']==region for r in hold])]) for region in sorted({r['region'] for r in hold})} for name,e in errors.items()},'inference_seconds':inference,'timing':'all three cached-feature predictions, excludes encoding, I/O and scoring/bootstrap','predictions_sha256':sha(D/'predictions.csv'),'holdout_embedding_sha256':ex['embedding_sha256'],'geometry_audit':json.loads((D/'geometry_audit.json').read_text()),'limitations':protocol['limitations'],'official_test_rescored':False}
 for cfg in protocol['models'].values():assert sha(ROOT/cfg['path'])==cfg['sha256']
 (D/'metrics.json').write_text(json.dumps(result,indent=2))
 for name,s in scores.items():print(name,json.dumps(s),flush=True)
 print('PAIRED',json.dumps(comparisons),flush=True)
if __name__=='__main__':main()
