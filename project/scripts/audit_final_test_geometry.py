"""Audit identity/sequence overlap and physical separation without predictions."""
import json,csv
import numpy as np,joblib
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,sha,read_csv
DEST=ROOT/'results/final_test_v1'
def main():
 p=json.loads((DEST/'protocol.json').read_text());modelpath=ROOT/p['model_path'];assert sha(modelpath)==p['model_sha256'];package=joblib.load(modelpath);manifest=DEST/'test_manifest.csv';assert sha(manifest)==p['test_manifest_sha256'];rows=read_csv(manifest)
 ll=np.array([[float(r['latitude']),float(r['longitude'])] for r in rows]);dist=BallTree(np.radians(package['training_latlon']),metric='haversine').query(np.radians(ll),k=1)[0][:,0]*6371.0088
 id_overlap=set(package['training_ids'])&{r['id'] for r in rows};seq_overlap=set(package['training_sequences'])&{r['sequence'] for r in rows};assert not id_overlap and not seq_overlap
 with (DEST/'test_geometry.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['test_row','id','nearest_fitted_training_km','at_least_1km']);w.writerows((i,r['id'],float(dist[i]),bool(dist[i]>=1)) for i,r in enumerate(rows))
 report={'model_sha256':p['model_sha256'],'test_manifest_sha256':p['test_manifest_sha256'],'images':len(rows),'shared_image_ids':len(id_overlap),'shared_sequences':len(seq_overlap),'minimum_training_distance_km':float(dist.min()),'median_training_distance_km':float(np.median(dist)),'under_1km_count':int((dist<1).sum()),'at_least_1km_count':int((dist>=1).sum()),'distance':'BallTree haversine, mean Earth radius6371.0088km','policy':p['geometry_policy']};(DEST/'geometry_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
