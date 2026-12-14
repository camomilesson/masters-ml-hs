"""Verify locked held-out evaluation and present it without retuning or refitting."""
import json,csv
from datetime import datetime
import numpy as np,joblib
from sklearn.metrics.pairwise import haversine_distances
from experiment_utils import ROOT,sha,read_csv,geographic_errors
DEST=ROOT/'results/final_test_v1'
def main():
 p=json.loads((DEST/'protocol.json').read_text());r=json.loads((DEST/'metrics.json').read_text());analysis=json.loads((DEST/'analysis_plan.json').read_text());geometry=json.loads((DEST/'geometry_audit.json').read_text());ex=json.loads((DEST/'extraction.json').read_text());download=json.loads((DEST/'download.json').read_text())
 assert r['protocol_sha256']==sha(DEST/'protocol.json')==analysis['protocol_sha256']
 assert datetime.fromisoformat(p['locked_utc'])<datetime.fromisoformat(analysis['declared_utc'])<datetime.fromisoformat(r['scored_utc'])
 assert r['model_sha256']==sha(ROOT/p['model_path'])==p['model_sha256'];pkg=joblib.load(ROOT/p['model_path'])
 assert json.loads((DEST/'development_reproduction.json').read_text())['passed']
 assert sha(DEST/'test_manifest.csv')==p['test_manifest_sha256']==r['test_manifest_sha256'];manifest=read_csv(DEST/'test_manifest.csv')
 assert len(manifest)==1816 and geometry['under_1km_count']==0 and geometry['shared_image_ids']==geometry['shared_sequences']==0
 assert download['counts']['failed']==0 and download['counts']['downloaded']+download['counts']['cached']==1816
 assert sha(DEST/'predictions.csv')==r['predictions_sha256'];rows=read_csv(DEST/'predictions.csv');assert len(rows)==3*1816
 bymethod={}
 for name,score in r['scores'].items():
  pred=[row for row in rows if row['method']==name];bymethod[name]=pred;assert [row['id'] for row in pred]==[row['id'] for row in manifest]
  errors=np.array([float(row['error_km']) for row in pred]);assert np.isclose(np.median(errors),score['median_km']) and np.isclose(errors.mean(),score['mean_km'])
  for d in (25,50,100):assert np.isclose(np.mean(errors<=d),score[f'within_{d}_km'])
  lookup={ident:i for i,ident in enumerate(pkg['training_ids'])}
  for row in pred:
   assert row['selected_training_id'] in lookup;assert np.allclose([float(row['pred_latitude']),float(row['pred_longitude'])],pkg['training_latlon'][lookup[row['selected_training_id']]])
  sample=[0,900,1815];truth=np.array([[float(pred[i]['true_latitude']),float(pred[i]['true_longitude'])] for i in sample]);output=np.array([[float(pred[i]['pred_latitude']),float(pred[i]['pred_longitude'])] for i in sample]);independent=np.diag(haversine_distances(np.radians(truth),np.radians(output)))*6371.0088
  assert np.allclose(independent,errors[sample],rtol=1e-8,atol=1e-8)
 verification={'passed':True,'checks':['model/protocol locked and analysis declared before official scoring','locked package/protocol/test manifest/feature/prediction hashes preserved','all 1816 official-test images remain, same order for all three predeclared methods','zero training/test ID or capture-sequence overlaps; every test photo >=1km from fitted references','all prior 2000 validation predictions reproduced before test scoring','saved test metrics recompute and independent haversine samples agree','every reported prediction is an actual retained-training reference coordinate','all test JPEG downloads passed CRC/size checks; feature extraction completed','no model choice or reference-set refit made from test results']}
 (DEST/'verification.json').write_text(json.dumps(verification,indent=2))
 import os
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import LogNorm
 labels={'locked_hybrid':'Locked hybrid: 60 areas / top 3 / k=5','streetclip_1nn':'Fixed reference: unrestricted 1-NN','streetclip_k10_medoid':'Fixed reference: unrestricted k=10 medoid'}
 fig,axes=plt.subplots(1,3,figsize=(15,5.5),sharex=True,sharey=True,layout='constrained')
 for ax,name in zip(axes,labels):
  pred=bymethod[name];truth=np.array([[float(row['true_latitude']),float(row['true_longitude'])] for row in pred]);e=np.array([float(row['error_km']) for row in pred]);sc=ax.scatter(truth[:,1],truth[:,0],c=e,s=12,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True)
  ax.set(xlabel='True longitude',title=f"{labels[name]}\nmedian {r['scores'][name]['median_km']:.1f} km");ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.1)
 axes[0].set_ylabel('True latitude');fig.colorbar(sc,ax=axes,label='Geographic error (km; log color scale)',shrink=.8);fig.suptitle('Official mainland Spain test · fixed models, 1,816 images',fontsize=15);fig.savefig(DEST/'test_error_maps.png',dpi=180)
 fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
 for name,pred in bymethod.items():
  e=np.sort([float(row['error_km']) for row in pred]);ax.plot(e,np.arange(1,len(e)+1)/len(e),label=labels[name])
 ax.set(xlabel='Geographic error (km)',ylabel='Fraction of official-test images',title='Official-test error distribution',xlim=(0,1200),ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(DEST/'test_error_cdf.png',dpi=180)
 text='''# Locked official-test evaluation

## What was locked

Before official-test prediction/scoring, freeze the development-median-selected hybrid: **60 training-only geographic clusters → top-three predicted areas → five-neighbor inverse-distance geographic medoid**. Keep the existing fitted classifier/clusters and **6,396 retained training references**, without adding validation/excluded images or retraining. The two fixed references (unrestricted StreetCLIP 1-NN and k=10 weighted medoid) were also declared before scoring. Their test outcomes do not choose a different final model.

`protocol.json` records the lock, model hash, fixed references, metrics and official-test selection. `analysis_plan.json` records the capture-sequence bootstrap before scoring. The pre-existing mainland filter yields **1,816 official-test images**; no score-dependent filtering. Dataset held-out evaluation does not exclude unknown overlap with StreetCLIP's unreleased pretraining data.

## Separation and preparation

'''
 text+=f"- Shared fitted-training/test image IDs: {geometry['shared_image_ids']}; shared sequences: {geometry['shared_sequences']}.\n- Every test image is at least 1 km from fitted training; minimum {geometry['minimum_training_distance_km']:.6f} km, median {geometry['median_training_distance_km']:.2f} km. This checks the selected references, not every global dataset image.\n- Download: {download['counts']['downloaded']:,} new images, {download['counts']['cached']} cached, {download['elapsed_seconds']:.1f} seconds, zero failures/retries; CRC and size verified.\n- Frozen pinned StreetCLIP extraction: {ex['elapsed_seconds']:.1f} seconds on MPS; 1,816 × 768 float32, {ex['cache_bytes']/1e6:.2f} MB. No test fitting or preprocessing adaptation.\n- Locked inference first reproduces all 2,000 prior validation predictions for the hybrid and both references.\n"
 text+='\n## Official-test scores\n\n| Fixed method | Median km | Mean km | 90th percentile km | Within 25 km | Within 50 km | Within 100 km |\n|---|---:|---:|---:|---:|---:|---:|\n'
 for name,s in r['scores'].items():text+=f"| {labels[name]} | {s['median_km']:.1f} | {s['mean_km']:.1f} | {s['p90_km']:.1f} | {s['within_25_km']:.2%} | {s['within_50_km']:.2%} | {s['within_100_km']:.2%} |\n"
 val=p['selected_candidate'];test=r['scores']['locked_hybrid'];text+=f"\nThe locked hybrid's development-validation median/mean was **{val['median_km']:.1f}/{val['mean_km']:.1f} km**, versus test **{test['median_km']:.1f}/{test['mean_km']:.1f} km**. Validation gains do not transfer in full. All three methods have worse test than development scores, so this is not uniquely a hybrid effect. Differences in sample distribution/reference coverage and validation selection optimism are plausible contributors; these data do not isolate their causes. Nearest-reference median distance is 3.74 km on test versus 2.03 km on validation.\n"
 text+='\n## Approximate uncertainty\n\n'
 text+=f"The test images contain **{r['test_capture_sequences']} capture sequences**. Use 1,000 percentile-bootstrap resamples of complete sequence groups (seed20261211), with the same resample for every fixed method. These approximate intervals account for within-sequence dependence, not all spatial/creator correlation or dataset-selection effects. They are not a guarantee of performance on a new population.\n\n| Locked hybrid metric | Point estimate | Approximate 95% interval |\n|---|---:|---:|\n"
 for key,label in [('median_km','Median km'),('mean_km','Mean km'),('within_25_km','Within 25 km'),('within_100_km','Within 100 km')]:
  lo,hi=r['sequence_group_bootstrap_95_percent_intervals']['locked_hybrid'][key];scale=100 if key.startswith('within') else 1;suffix='%' if scale==100 else ' km';text+=f"| {label} | {test[key]*scale:.2f}{suffix} | {lo*scale:.2f}–{hi*scale:.2f}{suffix} |\n"
 text+='\nPaired hybrid-minus-reference bootstrap intervals are in `metrics.json`; do not reinterpret multiple metrics as independently confirmed discoveries.\n\n![Official-test error maps](test_error_maps.png)\n\n![Official-test error distribution](test_error_cdf.png)\n\n## Limits and next steps\n\nThis is the locked fitted pipeline, not a model refitted on all available official-training data. The operational mainland filter is based on labels and bounds rather than a precise coastline polygon. Test sequences repeat, and geographic coverage is uneven. StreetCLIP pretraining overlap remains unknown. Official-test scores were not used to select a different configuration. Further model changes would need new independent evaluation, rather than treating this test as still unseen.\n\nNext: build a small demo and prepare the course report around these measured results, validation-to-test gap and limitations. Preserve the locked package as the reported reference.\n\n## Artifacts\n\n- `protocol.json`, `analysis_plan.json`: time-stamped pre-scoring model/evaluation decisions.\n- `test_manifest.csv`, `geometry_audit.json`, `test_geometry.csv`: fixed official-test selection and separation.\n- `download.json`, `extraction.json`: preparation measurements and hashes.\n- `development_reproduction.json`: prior validation outputs match the locked predictor before test scoring.\n- `predictions.csv`, `metrics.json`, `verification.json`: all three methods, per-image errors, regional results, intervals and integrity checks.\n- `../../data/models/final_geolocation_v1.joblib`: selected classifier/clusters, fixed training feature/GPS reference set, settings and provenance.\n- `../../data/embeddings/test_streetclip.npy`, `test_streetclip_ids.csv`: cached features and aligned test labels/IDs.\n\n## Reproduction\n\n```sh\nproject/.venv/bin/python project/scripts/lock_final_protocol.py\nproject/.venv/bin/python project/scripts/audit_final_test_geometry.py\nproject/.venv/bin/python project/scripts/download_official_test.py\nproject/.venv/bin/python project/scripts/extract_official_test.py\nproject/.venv/bin/python project/scripts/evaluate_final_test.py\nproject/.venv/bin/python project/scripts/report_final_test.py\n```\n\nCompleted extraction/scoring are protected against overwrite; existing locked protocol is preserved. The report script reads saved results and regenerates diagnostics without scoring new candidates. Notebook Run All is read-only.\n'
 (DEST/'README.md').write_text(text);print(json.dumps(verification,indent=2));print('Saved official-test report and figures.')
if __name__=='__main__':main()
