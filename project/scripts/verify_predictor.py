"""Verify inference packaging against frozen development artifacts; never refit."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from predictor import GeoPredictor

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',action='store_true');p.add_argument('--device',default='auto');args=p.parse_args()
    pilot=np.load(ROOT/'data/embeddings/pilot_streetclip.npy',mmap_mode='r')
    saved=np.load(ROOT/'results/full_expansion_v1/validation_predictions.npz');queries=pilot[saved['validation_pilot_rows']]
    report={'passed':True,'models':{}}
    for name in ['full_expansion_v1','soft_weighting_v1']:
        predictor=GeoPredictor(name,device=args.device)
        results=predictor.predict_embeddings(queries)
        coords=np.array([[r['latitude'],r['longitude']] for r in results])
        if name=='full_expansion_v1':
            expected=saved['predicted_latlon'];neighbors=saved['neighbor_training_rows']
        else:
            old=np.load(ROOT/'results/soft_weighting_v1/validation_predictions.npz');index=list(old['lambdas']).index(.005)
            expected=old['predicted_latlon'][index];neighbors=old['neighbor_training_rows'][index]
        assert np.array_equal(coords,expected)
        for i,result in enumerate(results):
            assert [r['reference_id'] for r in result['matches']]==[predictor.references[j]['id'] for j in neighbors[i]]
            assert sum(r['selected'] for r in result['matches'])==1
            assert result['selected_reference_id']==next(r['reference_id'] for r in result['matches'] if r['selected'])
            assert abs(sum(r['aggregation_weight'] for r in result['matches'])-1)<1e-12
        for i in [0,1,63,64,127,500,1000,1999]:
            single=predictor.predict_embeddings(queries[i])[0]
            assert (single['latitude'],single['longitude'])==tuple(expected[i])
        for invalid in [np.zeros(768),np.full(768,np.nan),np.zeros((0,768)),np.ones(512)]:
            try:predictor.predict_embeddings(invalid)
            except ValueError:pass
            else:raise AssertionError('Invalid query accepted')
        entry={'development_predictions_exact':len(results),'all_neighbor_ids_exact':True,'single_query_consistency_checks':8,'invalid_features_rejected':True,'model_sha256':predictor.model_sha256}
        if args.images and name=='full_expansion_v1':
            import csv
            from PIL import Image
            with (ROOT/'audit/split_v1.csv').open() as f:rows=list(csv.DictReader(f))
            indices=[0,1,63,64,127,255,500,777,999,1000,1200,1400,1600,1800,1900,1999]
            paths=[ROOT/'data/images/train'/f"{rows[int(saved['validation_pilot_rows'][i])]['id']}.jpg" for i in indices]
            encoded=predictor.encode(paths)
            assert np.allclose(encoded,queries[indices],atol=1e-4,rtol=1e-4)
            raw=predictor.predict_embeddings(encoded)
            assert np.array_equal([[r['latitude'],r['longitude']] for r in raw],expected[indices])
            with Image.open(paths[0]) as image:
                from_image=predictor.predict(image)
            from_path=predictor.predict(paths[0])
            assert (from_image['latitude'],from_image['longitude'])==tuple(expected[0])
            assert (from_path['latitude'],from_path['longitude'])==tuple(expected[0])
            json.dumps(from_path,allow_nan=False)
            entry.update(raw_image_checks=len(indices),maximum_feature_difference=float(np.max(np.abs(encoded-queries[indices]))),pillow_and_path_agree=True,json_serializable=True,device=predictor.device,warm_single_photo_seconds=from_path['elapsed_seconds'])
        report['models'][name]=entry
        print(name,'passed',flush=True)
        del predictor
    dest=ROOT/'results/predictor_v1';dest.mkdir(exist_ok=True)
    filename='verification.json' if args.images else 'embedding_verification.json'
    (dest/filename).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
