"""Adopt the measured 80/20 + 1 km trial as immutable validation split v1."""
import csv,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from sklearn.neighbors import BallTree
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def main():
    source=ROOT/'audit/pilot_manifest.csv';trial=ROOT/'audit/trial_80_20_1km.csv'
    manifest=read(source);rows=read(trial);summary=json.loads((ROOT/'audit/trial_80_20_1km.json').read_text())
    assert sha(source)==summary['source_manifest_sha256']
    assert len(rows)==len(manifest)==10000
    assert [r['id'] for r in rows]==[r['id'] for r in manifest]
    assert [int(r['pilot_row']) for r in rows]==list(range(len(rows)))
    assert len({r['sequence'] for r in rows})==10000
    for a,b in zip(rows,manifest):
        assert all(a[k]==b[k] for k in ('id','latitude','longitude','region','sequence'))
    roles=np.array([r['split'] for r in rows]);ll=np.radians([[float(r['latitude']),float(r['longitude'])] for r in rows])
    assert set(roles)=={'train','validation','excluded_buffer'}
    assert [int((roles==x).sum()) for x in ('train','validation','excluded_buffer')]==[6396,2000,1604]
    val=roles=='validation';train=roles=='train';excluded=roles=='excluded_buffer'
    nearest=BallTree(ll[val],metric='haversine').query(ll[~val],k=1)[0][:,0]*6371.0088
    assert np.allclose(nearest,[float(r['nearest_validation_km']) for r in rows if r['split']!='validation'],atol=1e-8,rtol=0)
    assert nearest[train[~val]].min()>=1
    assert nearest[excluded[~val]].max()<1
    frozen=ROOT/'audit/split_v1.csv'
    if frozen.exists():assert frozen.read_bytes()==trial.read_bytes(),'Refusing to overwrite a different frozen split'
    else:frozen.write_bytes(trial.read_bytes())
    record=summary|{'status':'frozen','split_id':'split_v1','adopted_utc':datetime.now(timezone.utc).isoformat(),'authorization':'User requested freezing this measured split before running the three baselines.','source_trial_sha256':sha(trial),'split_csv_sha256':sha(frozen),'nearest_separation_recomputed':'BallTree haversine; independent implementation agrees with saved pairwise calculation'}
    dest=ROOT/'audit/split_v1.json'
    if dest.exists():
        old=json.loads(dest.read_text());assert old['split_csv_sha256']==sha(frozen)
    else:dest.write_text(json.dumps(record,indent=2))
    print('Frozen split_v1 verified: 6,396 train / 2,000 validation / 1,604 excluded; >=1 km separation.')
if __name__=='__main__':main()
