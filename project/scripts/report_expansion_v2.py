"""Verify expansion artifacts and render results without fitting or scoring models."""
import json,csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,read_csv,sha,geographic_errors,metrics
D=ROOT/'results/data_expansion_v2';p=json.loads((D/'protocol.json').read_text());m=json.loads((D/'metrics.json').read_text());diag=json.loads((ROOT/'results/retrieval_diagnostics_v2/metrics.json').read_text())
assert m['protocol_sha256']==sha(D/'protocol.json')
extra=read_csv(D/'additional_training.csv');hold=read_csv(D/'fresh_holdout.csv');split=read_csv(ROOT/'audit/split_v1.csv');oldtrain=[r for r in split if r['split']=='train'];val=[r for r in split if r['split']=='validation'];train=oldtrain+extra
assert len(train)==26396 and len(hold)==1000 and len({r['sequence'] for r in hold})==1000
assert not {r['sequence'] for r in train}&{r['sequence'] for r in val+hold}
assert not {r['id'] for r in train}&{r['id'] for r in val+hold}
def coord(rows):return np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])
minimum=float(BallTree(np.radians(coord(val+hold)),metric='haversine').query(np.radians(coord(train)),k=1)[0].min()*6371.0088);assert minimum>=1
assert max(Counter(r['sequence'] for r in train).values())<=4
for name,key in [('additional_training.csv','additional_training_sha256'),('fresh_holdout.csv','fresh_holdout_sha256'),('download_manifest.csv','download_manifest_sha256')]:assert sha(D/name)==p[key]
ex=json.loads((D/'extraction.json').read_text());assert sha(ROOT/'data/embeddings/expansion_v2_streetclip.npy')==ex['embedding_sha256']
download=json.loads((D/'download_full.json').read_text());assert download['counts']['failed']==0 and download['counts']['downloaded']+download['counts']['cached']==21000
pred=np.load(D/'validation_predictions.npz')
for s in m['scores']:
 recomputed=metrics(geographic_errors(coord(val),pred[f"{s['training_images']}_{s['method']}"]))
 for k in recomputed:assert abs(recomputed[k]-s[k])<1e-8
street=json.loads((ROOT/'results/streetclip_v1/metrics.json').read_text());original_hybrid=json.loads((ROOT/'results/hybrid_geolocation_v1/metrics.json').read_text())
original_scores={'hybrid':original_hybrid['selected_by_median'],'streetclip_1nn':street['selected_knn_by_median'],'streetclip_k10_medoid':street['best_knn_by_mean']}
for s in m['scores']:
 if s['training_images']==6396:
  for key in ['median_km','mean_km','within_25_km','within_50_km','within_100_km']:assert abs(s[key]-original_scores[s['method']][key])<1e-8
verification={'passed':True,'original_baseline_reproduction':m['baseline_reproduction_passed'],'disjoint_training_validation_holdout_sequences':True,'minimum_training_to_heldout_km':minimum,'fresh_holdout_scored':False,'official_test_rescored':False,'scores_independently_recomputed':True,'protocol_sha256':sha(D/'protocol.json')};(D/'verification.json').write_text(json.dumps(verification,indent=2))
fig,axes=plt.subplots(1,3,figsize=(14,4))
for method,label in [('hybrid','Area-gated medoid'),('streetclip_1nn','Unrestricted 1-NN'),('streetclip_k10_medoid','Unrestricted 10-NN medoid')]:
 rows=[s for s in m['scores'] if s['method']==method]
 for ax,key,title in zip(axes,['median_km','mean_km','within_100_km'],['Validation median error (km)','Validation mean error (km)','Within 100 km (%)']):
  ax.plot([s['training_images'] for s in rows],[s[key]*(100 if key.startswith('within') else 1) for s in rows],marker='o',label=label);ax.set_title(title);ax.set_xlabel('Retained training references');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Data expansion: same 2,000-image development validation; fresh holdout unscored');fig.tight_layout();fig.savefig(D/'learning_curve.png',dpi=150);plt.close(fig)
text='# Data expansion v2 — development results\n\n'
text+='The official-test model and its scores are preserved. This follow-up compares nested training sets on the original development validation only. A fresh 1,000-image holdout was frozen before downloads; it remains unscored.\n\n'
text+='## Retrieval diagnostics motivating the experiment\n\nOn validation, a reference within25km exists among the unrestricted top20 visual matches for73.05% of queries, versus31.65% for top1. The top-three-area gate removes every reference within25km for29.41% of queries that have one. These use true query locations to inspect candidates; they are oracle diagnostics, not achievable prediction scores. Nearby geographic reference coverage is already strong (median2.03km), so more data is a learning experiment, not evidence that geographic sparsity is the main problem.\n\n'
text+='## Sampling and evaluation\n\n20,000 additional training images, selected by0.25-degree spatial round robin, expand the10,000-image original development corpus to30,000. The original6,396 retained training references grow to16,396 and26,396. Original2,000 validation and1,604 excluded pilot rows stay out of training. Fresh holdout:1,000 new capture sequences, >=1km from every original pilot image; all their sequences excluded from training. Every training reference is >=1km from both validation and fresh holdout.\n\n'
text+='There are only19,556 mainland source sequences. The expansion permits up to4 training images per sequence and prefers new sequences; a cap of3 could supply only19,200 of the20,000 additions after exclusion/buffering. Thus the comparison changes both image count and within-sequence sampling; validation and holdout remain sequence-disjoint from training.\n\n'
text+='Keep the pinned StreetCLIP encoder/preprocessing unchanged. Refit train-only KMeans60 and StandardScaler+LogisticRegression C1 at each expanded size, then use top3 areas/k5 inverse-distance geographic medoid. Original-size model is reused and its median reproduced exactly. Also compare fixed unrestricted1NN and k10medoid. No new hyperparameter sweep.\n\n'
text+='| Training images | Method | Median km | Mean km | Within25km | Within100km |\n|---:|---|---:|---:|---:|---:|\n'
for s in m['scores']:text+=f"| {s['training_images']:,} | {s['method']} | {s['median_km']:.1f} | {s['mean_km']:.1f} | {s['within_25_km']:.1%} | {s['within_100_km']:.1%} |\n"
text+='\n![Learning curve](learning_curve.png)\n\n'
base=next(s for s in m['scores'] if s['training_images']==6396 and s['method']=='hybrid');large=next(s for s in m['scores'] if s['training_images']==26396 and s['method']=='hybrid')
text+=f"The fixed hybrid median changes from{base['median_km']:.1f} to{large['median_km']:.1f}km; mean changes from{base['mean_km']:.1f} to{large['mean_km']:.1f}km. These remain development results, not a new independent test result.\n\n"
text+=f"Download: {download['elapsed_seconds']:.1f}s, {download['downloaded_jpeg_bytes']/1e6:.1f}MB new JPEGs, no failures. Extract20,000 embeddings: {ex['elapsed_seconds']:.1f}s ({20000/ex['elapsed_seconds']:.2f}images/s), float32 shape20,000×768.\n\n"
text+='## Limits and next step\n\nThe middle and largest training sets both cover12,580 distinct sequences; the final10,000 additions add views from existing sequences. Fresh holdout coverage is uneven (Murcia2, Castilla-La Mancha4, Catalonia235 of1,000), reflecting the unused-sequence and distance constraints. It supports a fresh aggregate check for this selected sample, not a population-representative Spain estimate or reliable per-region conclusions. See sampling_audit.json and sampling_map.png.\n\nFresh holdout remains unscored; use validation to decide whether to test soft geographic weighting or learned feature ranking before a new final check. Do not select based on the already viewed official test. Larger data sets include repeated training sequences, geographic/photographer dependence may persist, and external StreetCLIP pretraining overlap remains unknown. More training rows do not guarantee better retrieval.\n\nScripts: prepare_expansion_v2.py, download_expansion_v2.py, extract_expansion_v2.py, evaluate_expansion_v2.py, report_expansion_v2.py. Notebook execution reads saved artifacts only.\n'
(D/'README.md').write_text(text);print(json.dumps(verification,indent=2))
