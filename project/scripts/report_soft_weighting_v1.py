"""Independent checks, plots and report for the saved soft-weighting sweep."""
import json
from datetime import datetime
import numpy as np,joblib
from experiment_utils import ROOT,load_data,read_csv,sha,metrics,geographic_errors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=ROOT/'results/soft_weighting_v1';m=json.loads((D/'metrics.json').read_text());p=json.loads((D/'protocol.json').read_text());a=np.load(D/'validation_predictions.npz');d=load_data();rows=read_csv(ROOT/'results/data_expansion_v2/additional_training.csv')
assert m['protocol_sha256']==sha(D/'protocol.json') and datetime.fromisoformat(p['declared_utc'])<datetime.fromisoformat(m['completed_utc'])
assert sha(ROOT/'data/models/expansion_v2_26396.joblib')==m['config']['model_sha256']
assert np.array_equal(a['validation_pilot_rows'],d['vi']);assert np.array_equal(a['lambdas'],m['config']['lambdas'])
ll=np.concatenate([d['ll'][d['ti']],np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])]);true=d['ll'][d['vi']]
for j,s in enumerate(m['scores']):
 actual=metrics(geographic_errors(true,a['predicted_latlon'][j]))
 for key in actual:assert abs(actual[key]-s[key])<1e-8
assert np.array_equal(a['hard_prediction'],np.load(ROOT/'results/data_expansion_v2/validation_predictions.npz')['26396_hybrid'])
# Recompute ranking by direct normalized dot products, and medoids using scalar-query distances.
old=np.load(ROOT/'data/embeddings/pilot_streetclip.npy');xt=np.concatenate([old[d['ti']],np.load(ROOT/'data/embeddings/expansion_v2_streetclip.npy')]).astype(float);xv=old[d['vi']].astype(float);xt/=np.linalg.norm(xt,axis=1,keepdims=True);xv/=np.linalg.norm(xv,axis=1,keepdims=True)
pkg=joblib.load(ROOT/'data/models/expansion_v2_26396.joblib');labels=pkg['training_labels'];prob=np.load(D/'validation_area_probabilities.npy');cols=np.searchsorted(pkg['classifier'].classes_,labels)
for q in np.linspace(0,1999,10,dtype=int):
 cosine=np.maximum(1-xt@xv[q],0)
 for j,strength in enumerate(a['lambdas']):
  ix=a['neighbor_training_rows'][j,q];assert len(set(ix.tolist()))==5
  cost=cosine-strength*np.log(np.maximum(prob[q,cols],1e-12));assert np.max(cost[ix])<=np.partition(cost,4)[4]+1e-10
  cd=cosine[ix];assert np.allclose(cd,a['neighbor_cosine_distances'][j,q],rtol=0,atol=1e-12)
  w=(cd==0).astype(float) if (cd==0).any() else 1/cd;w/=w.sum();pair=np.array([geographic_errors(np.repeat(ll[i][None,:],5,axis=0),ll[ix]) for i in ix]);choice=np.argmin(pair@w)
  assert np.allclose(ll[ix[choice]],a['predicted_latlon'][j,q],rtol=0,atol=1e-10)
bi=int(np.argmin([s['median_km'] for s in m['scores']]));best=m['selected_by_median'];assert best==m['scores'][bi]
ranked=pkg['classifier'].classes_[np.argsort(-prob,axis=1,kind='stable')];selected_labels=labels[a['neighbor_training_rows'][bi]];outside=~(selected_labels[:,:,None]==ranked[:,:3][:,None,:]).any(axis=2)
checks={'passed':True,'predeclared_protocol':True,'all_candidate_scores_recomputed':True,'hard_gate_predictions_reproduced':True,'sampled_ranking_and_medoid_checks':70,'unchanged_area_model_hash':True,'fresh_holdout_scored':False,'official_test_rescored':False,'selected_queries_with_any_neighbor_outside_hard_gate':float(outside.any(axis=1).mean()),'protocol_sha256':sha(D/'protocol.json')};(D/'verification.json').write_text(json.dumps(checks,indent=2))
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,key,title in zip(axes,['median_km','mean_km','within_25_km'],['Median error (km)','Mean error (km)','Within 25 km (%)']):
 factor=100 if key.startswith('within') else 1
 ax.plot([s['lambda'] for s in m['scores']],[s[key]*factor for s in m['scores']],marker='o',label='Soft ranking');ax.axhline(m['hard_baseline'][key]*factor,color='tab:orange',linestyle='--',label='Hard top-3 gate');ax.scatter([best['lambda']],[best[key]*factor],color='tab:green',s=65,zorder=4,label='Selected lambda');ax.set_xscale('symlog',linthresh=.005);ax.set_xlabel('Area weighting strength λ');ax.set_title(title);ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Soft geographic weighting · 26,396 training / 2,000 development validation');fig.tight_layout();fig.savefig(D/'sweep.png',dpi=150);plt.close(fig)
text='''# Soft geographic weighting — development experiment

Keep the expanded 26,396-image training reference, saved 60-area classifier, StreetCLIP embeddings, k=5 and medoid aggregation unchanged. Replace the hard top-three-area exclusion with a finite ranking score for every reference:

`score = cosine_similarity + λ × log(max(P(reference_area | query), 1e-12))`

Select the five highest-scoring references, then take the same geographic medoid weighted by **original cosine distance**. The area score changes ranking only. The probabilities are uncalibrated. λ=0 is unrestricted k=5, which differs from the earlier k=1/k=10 reference baselines.

Predeclare seven λ values: 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2. Select by minimum development median error (first candidate wins ties). No model refit, new images or encoding. Reproduce the hard-gate predictions before comparing.

| Method / λ | Median km | Mean km | Within 25 km | Within 100 km |
|---|---:|---:|---:|---:|
'''
for label,s in [('Hard top-3 gate',m['hard_baseline'])]+[(str(s['lambda']),s) for s in m['scores']]:text+=f"| {label} | {s['median_km']:.1f} | {s['mean_km']:.1f} | {s['within_25_km']:.1%} | {s['within_100_km']:.1%} |\n"
hard=m['hard_baseline'];text+=f"\nSelected **λ={best['lambda']}**, giving **{best['median_km']:.1f} km median / {best['mean_km']:.1f} km mean**, versus {hard['median_km']:.1f}/{hard['mean_km']:.1f} km with the hard gate. Median improves {(1-best['median_km']/hard['median_km']):.1%}; mean improves {(1-best['mean_km']/hard['mean_km']):.1%}. Within 25 km rises from {hard['within_25_km']:.1%} to {best['within_25_km']:.1%}. Selected candidate neighbours extend outside the old top-three-area gate for {checks['selected_queries_with_any_neighbor_outside_hard_gate']:.1%} of validation queries. That is a diagnostic of changed candidates, not a causal attribution of all gains.\n\n"
text+='''![Sweep](sweep.png)

A small area preference improves over both unrestricted k=5 and hard gating; stronger weights worsen the scores. This supports letting strong visual matches survive an uncertain area prediction on this development sample. No additional λ search was run after inspecting these results.

## Verification and limits

All saved candidate scores independently recompute; 70 sampled ranking/medoid calculations pass; the previous hard-gate predictions reproduce exactly; the classifier hash is unchanged. The protocol was saved before scoring. The fresh 1,000-image holdout remains unencoded and unscored, and the official test was not rescored. This is seven-way selection on a repeatedly used development validation set, so the improvement needs a fresh check. Repeated training sequences, uneven fresh-holdout geography and unknown external encoder pretraining overlap remain limitations.

Next recommendation: freeze the selected soft candidate and evaluation protocol, then compare it with the fixed hard gate on the reserved holdout before further tuning.

Artifacts: protocol.json, metrics.json, verification.json, validation_predictions.npz (all seven configurations plus hard-gate predictions), validation_area_probabilities.npy, and data/models/soft_weighting_v1.joblib. Run scripts/soft_weighting_v1.py explicitly to train no new weights and score development; completed runs are protected against overwrite. Run scripts/report_soft_weighting_v1.py to verify/render existing artifacts. Notebook Run All remains read-only.
'''
(D/'README.md').write_text(text);print(json.dumps(checks,indent=2))
