"""Check saved metrics, split isolation and serialized predictor consistency."""
import csv,hashlib,json
from pathlib import Path
import joblib,numpy as np
from pyproj import CRS,Transformer
from sklearn.metrics.pairwise import haversine_distances
ROOT=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
    dest=ROOT/'results/baselines_v1';report=json.loads((dest/'metrics.json').read_text());split=read(ROOT/'audit/split_v1.csv');pred=read(dest/'validation_predictions.csv')
    assert hashlib.sha256((dest/'validation_predictions.csv').read_bytes()).hexdigest()==report['predictions_sha256']
    assert hashlib.sha256((ROOT/'audit/split_v1.csv').read_bytes()).hexdigest()==report['split_csv_sha256']
    model=joblib.load(ROOT/'data/models/baselines_v1.joblib');ti=model['training_pilot_rows'];vi=np.array([i for i,r in enumerate(split) if r['split']=='validation'])
    X=np.load(ROOT/'data/embeddings/pilot_resnet18_imagenet1k_v1.npy',mmap_mode='r')
    assert len(pred)==6000 and np.all([split[i]['split']=='train' for i in ti])
    assert len(ti)==6396 and model['models']['nearest_neighbor'].n_samples_fit_==6396
    scaler=model['models']['ridge'].named_steps['standardscaler']
    assert int(scaler.n_samples_seen_)==6396
    assert np.allclose(scaler.mean_,np.array(X[ti],dtype=np.float64).mean(axis=0))
    inverse=Transformer.from_crs(CRS.from_proj4(model['projection']),'EPSG:4326',always_xy=True)
    actual=np.array([[float(split[i]['latitude']),float(split[i]['longitude'])] for i in vi]);byid={r['id']:r for r in split}
    for name in report['models']:
        rows=[r for r in pred if r['model']==name]
        assert [r['id'] for r in rows]==[split[i]['id'] for i in vi]
        errors=np.array([float(r['error_km']) for r in rows]);r=report['models'][name]
        assert np.isclose(np.median(errors),r['median_km']) and np.isclose(errors.mean(),r['mean_km'])
        for d in (25,50,100):assert np.isclose(np.mean(errors<=d),r[f'within_{d}_km'])
        predicted=np.array([[float(r['pred_latitude']),float(r['pred_longitude'])] for r in rows])
        samples=np.array([0,317,1000,1999])
        independent=np.diag(haversine_distances(np.radians(actual[samples]),np.radians(predicted[samples])))*6371.0088
        assert np.allclose(independent,errors[samples],rtol=1e-8,atol=1e-8)
        if name=='nearest_neighbor':
            for row in rows:
                match=byid[row['nearest_training_id']];assert match['split']=='train'
                assert np.allclose([float(row['pred_latitude']),float(row['pred_longitude'])],[float(match['latitude']),float(match['longitude'])])
        else:
            xy=model['models'][name] if name=='constant_mean' else model['models'][name].predict(np.array(X[vi[samples]],dtype=np.float64))
            if name=='constant_mean':xy=np.tile(xy,(len(samples),1))
            lon,lat=inverse.transform(xy[:,0]*1000,xy[:,1]*1000)
            assert np.allclose(np.column_stack([lat,lon]),predicted[samples],rtol=0,atol=1e-8)
    receipt={'passed':True,'checks':['prediction hashes and frozen split hash','same 2000 validation IDs for every model','all 6396 training references eligible; no validation/excluded retrieval entries','ridge scaler fit to retained training features only','saved metrics and threshold scores recompute from prediction CSV','independent sklearn haversine spot checks','retrieved coordinates agree with retained reference IDs','serialized regressors reproduce saved predictions']}
    (dest/'verification.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
