"""Freeze the three fixed models and analysis before fresh-holdout inference."""
import json,zlib
from datetime import datetime,timezone
from collections import Counter
import numpy as np,joblib
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,read_csv,sha
D=ROOT/'results/holdout_comparison_v1';D.mkdir(exist_ok=True)
if (D/'protocol.json').exists():raise FileExistsError('Holdout protocol already locked')
source=ROOT/'results/data_expansion_v2/fresh_holdout.csv';exp=json.loads((ROOT/'results/data_expansion_v2/protocol.json').read_text());assert sha(source)==exp['fresh_holdout_sha256']
rows=read_csv(source);assert len(rows)==len({r['sequence'] for r in rows})==len({r['id'] for r in rows})==1000
split=read_csv(ROOT/'audit/split_v1.csv');oldtrain=[r for r in split if r['split']=='train'];extra=read_csv(ROOT/'results/data_expansion_v2/additional_training.csv');train=oldtrain+extra
assert len(train)==26396 and sha(ROOT/'results/data_expansion_v2/additional_training.csv')==exp['additional_training_sha256']
def ll(rs):return np.radians([[float(r['latitude']),float(r['longitude'])] for r in rs])
audit={}
for name,refs in [('original',oldtrain),('expanded',train)]:
 assert not {r['id'] for r in refs}&{r['id'] for r in rows};assert not {r['sequence'] for r in refs}&{r['sequence'] for r in rows}
 nearest=BallTree(ll(refs),metric='haversine').query(ll(rows),k=1)[0][:,0]*6371.0088;assert nearest.min()>=1
 audit[name]={'training_images':len(refs),'shared_ids':0,'shared_sequences':0,'minimum_distance_km':float(nearest.min()),'median_nearest_reference_km':float(np.median(nearest))}
for r in rows:
 image=(ROOT/'data/images/train'/f"{r['id']}.jpg").read_bytes();assert len(image)==int(r['uncompressed']) and zlib.crc32(image)==int(r['crc'])
model_paths={'original_hard':'data/models/hybrid_geolocation_v1.joblib','expanded_hard':'data/models/expansion_v2_26396.joblib','expanded_soft':'data/models/soft_weighting_v1.joblib'}
soft=joblib.load(ROOT/model_paths['expanded_soft']);assert soft['selected_lambda']==.005
selected=json.loads((ROOT/'results/soft_weighting_v1/metrics.json').read_text());assert selected['selected_by_median']['lambda']==.005
(D/'holdout_manifest.csv').write_bytes(source.read_bytes());(D/'geometry_audit.json').write_text(json.dumps({'passed':True,'holdout_images':1000,'unique_sequences':1000,'crc_and_size_verified_images':1000,'references':audit,'regions':dict(sorted(Counter(r['region'] for r in rows).items()))},indent=2))
protocol={'locked_utc':datetime.now(timezone.utc).isoformat(),'status':'fixed comparison before fresh-holdout scoring; no candidate selection from scores','holdout_manifest_sha256':sha(D/'holdout_manifest.csv'),'reservation_protocol_sha256':sha(ROOT/'results/data_expansion_v2/protocol.json'),'models':{name:{'path':path,'sha256':sha(ROOT/path),'training_images':6396 if name=='original_hard' else 26396,'areas':60,'k':5,'rule':'top3 hard gate' if name!='expanded_soft' else 'cosine_similarity + 0.005*log(max(area_probability,1e-12)); all areas eligible','aggregation':'geographic medoid weighted by inverse ORIGINAL cosine distance'} for name,path in model_paths.items()},'selected_candidate':'expanded_soft','selection_source':'earlier seven-lambda development-validation sweep; lambda fixed0.005','encoder_configuration':{'model_id':'geolocal/StreetCLIP','revision':json.loads((ROOT/'results/streetclip_v1/model_provenance.json').read_text())['revision'],'preprocessing':'same pinned official CLIPImageProcessor RGB/resize336/centercrop336/CLIP normalization','dtype':'float32','attention':'sdpa','batch_size':16},'feature_sources':{name:{'path':path,'sha256':sha(ROOT/path)} for name,path in [('pilot','data/embeddings/pilot_streetclip.npy'),('additional','data/embeddings/expansion_v2_streetclip.npy')]},'analysis':{'primary':'paired expanded_soft minus expanded_hard median error km; no winner selection or retuning from holdout','secondary':'expanded_hard minus original_hard; all three mean/median/p90 and within25/50/100','bootstrap_repetitions':2000,'seed':20261211,'metrics':['median_km','mean_km','p90_km','within_25_km','within_50_km','within_100_km'],'resampling':'paired capture-sequence bootstrap; each of1000 sequences has one selected image, so equivalent to paired image bootstrap','intervals':'approximate95% percentile; same resamples for all models; do not capture all spatial or photographer dependence'},'safeguards':['Reproduce original2000 development predictions for all three models before fresh scoring.','No refit; no change to classifier, references, lambda, k or medoid weighting.','Keep1000 holdout images, identical order for all three models.','No official-test rescoring.'],'limitations':['Holdout has uneven geography: Murcia2, Castilla-La Mancha4, Catalonia235; results describe selected sample, not population-representative Spain.','Sequence separation and1km buffer do not ensure full visual/spatial/photographer independence.','Unknown overlap with external StreetCLIP pretraining.','After this check the holdout is exposed; future reuse must be described accordingly.']}
(D/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps({'locked':True,'protocol_sha256':sha(D/'protocol.json'),'geometry':audit},indent=2))
