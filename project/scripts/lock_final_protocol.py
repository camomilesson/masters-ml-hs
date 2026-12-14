"""Lock the declared median-selected hybrid and official-test protocol before scoring."""
import json,csv
from datetime import datetime,timezone
import numpy as np,joblib
from experiment_utils import ROOT,load_data,sha,read_csv
DEST=ROOT/'results/final_test_v1'
def main():
 DEST.mkdir(parents=True,exist_ok=True)
 if (DEST/'protocol.json').exists():
  print('Existing final-test protocol is locked; preserving it.');return
 data=load_data();hybrid=json.loads((ROOT/'results/hybrid_geolocation_v1/metrics.json').read_text());candidate=hybrid['selected_by_median']
 assert (candidate['clusters'],candidate['top_areas'],candidate['k'],candidate['aggregation'])==(60,3,5,'inverse_distance_geographic_medoid')
 features=ROOT/'data/embeddings/pilot_streetclip.npy';extraction=json.loads((ROOT/'results/streetclip_v1/extraction.json').read_text());assert sha(features)==hybrid['provenance']['embedding_sha256']==extraction['embedding_sha256']
 models=joblib.load(ROOT/'data/models/hybrid_geolocation_v1.joblib');selected=models['models'][60];assert np.array_equal(selected['training_pilot_rows'],data['ti'])
 package={'classifier':selected['classifier'],'clusterer':selected['clusterer'],'training_labels':selected['training_labels'],'training_pilot_rows':data['ti'],'training_ids':[data['split'][i]['id'] for i in data['ti']],'training_sequences':[data['split'][i]['sequence'] for i in data['ti']],'training_latlon':data['ll'][data['ti']],'training_features':np.array(np.load(features,mmap_mode='r')[data['ti']],dtype=np.float64),'candidate':candidate,'provenance':hybrid['provenance'],'encoder_configuration':extraction['model']}
 modelpath=ROOT/'data/models/final_geolocation_v1.joblib';joblib.dump(package,modelpath)
 metadata=read_csv(ROOT/'data/metadata/test_mainland.csv');downloads={r['id']:r for r in read_csv(ROOT/'data/metadata/test_download.csv')};assert len(metadata)==1816 and len({r['id'] for r in metadata})==1816
 manifest=DEST/'test_manifest.csv';fields=['test_row','id','latitude','longitude','region','sequence','archive','name','compressed','uncompressed','offset','method','crc']
 with manifest.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for i,r in enumerate(metadata):
   source=downloads[r['id']];w.writerow({'test_row':i,**{k:r[k] for k in ('id','latitude','longitude','region','sequence')},**{k:source[k] for k in ('archive','name','compressed','uncompressed','offset','method','crc')}})
 dataset=json.loads((ROOT/'audit/dataset_provenance.json').read_text())
 protocol={'locked_utc':datetime.now(timezone.utc).isoformat(),'status':'locked before official-test predictions/scoring','selection_rule':'existing declared development-validation median-distance criterion; no test-driven choice','selected_candidate':candidate,'reference_training_rows':6396,'refitting':'none; use existing fitted classifier, clusters and same 6396 retained-training reference images','model_path':'data/models/final_geolocation_v1.joblib','model_sha256':sha(modelpath),'provenance':hybrid['provenance'],'encoder_configuration':extraction['model'],'dataset_revision':dataset['revision_observed'],'test_count':1816,'test_manifest_sha256':sha(manifest),'test_source_metadata_sha256':sha(ROOT/'data/metadata/test_mainland.csv'),'test_selection':'pre-existing mainland filter from data audit; official test split, country ES, exclude islands/Ceuta/Melilla, bounds 35.9..43.85 lat and -9.6..3.4 lon; no score-based filtering','geometry_policy':'report all 1816 official-subset images as primary; audit separation before scoring; if any are under 1 km from fitted training, additionally report predeclared >=1 km subset without retraining or changing the primary selection','fixed_references':[{'name':'streetclip_1nn','k':1,'aggregation':'retrieved training GPS'},{'name':'streetclip_k10_medoid','k':10,'aggregation':'inverse-distance geographic medoid, unrestricted'}],'evaluation':'spherical haversine radius6371.0088km; median/mean, within25/50/100km, p90; same test images for every method','post_test_policy':'do not use scores to change selection, reference set, hyperparameters or filter; subsequent changes would require new independent evaluation','pretraining_caveat':'StreetCLIP training images are unreleased; overlap cannot be ruled out even with a dataset-held-out test.'}
 (DEST/'protocol.json').write_text(json.dumps(protocol,indent=2));print('Locked model:',candidate['name'],'and',len(metadata),'official-test images before scoring.')
if __name__=='__main__':main()
