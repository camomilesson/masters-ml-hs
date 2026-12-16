"""Curate saved research for the presentation; no fitting or new evaluation."""
import os,json,csv,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'.cache'))
import nbformat,numpy as np,joblib
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=ROOT/'game/public/research';D.mkdir(parents=True,exist_ok=True)
def read(name):return json.loads((ROOT/'results'/name/'metrics.json').read_text())
def csvrows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stage(label,refs,score,source,lesson):return {'label':label,'references':refs,'median':score['median_km'],'mean':score['mean_km'],'within25':score['within_25_km'],'within100':score['within_100_km'],'source':source,'lesson':lesson}
b=read('baselines_v1');ridge=read('ridge_sweep_v1');mlp=read('mlp_v1');resnet=read('resnet_comparison_v1');knn=read('knn_sweep_v1');clip=read('streetclip_v1');hybrid=read('hybrid_geolocation_v1');exp=read('data_expansion_v2');soft=read('soft_weighting_v1');full=read('full_expansion_v1');hold=read('holdout_comparison_v1');official=read('final_test_v1');finaltest=read('full_model_test_v1')
expanded_hard=next(s for s in exp['scores'] if s['training_images']==26396 and s['method']=='hybrid')
stages=[stage('Constant location',6396,b['models']['constant_mean'],'baselines_v1','Establish what an image-free predictor can do.'),stage('ResNet18 · 1-NN',6396,b['models']['nearest_neighbor'],'baselines_v1','Some close matches, but a large failure tail.'),stage('ResNet18 · tuned ridge',6396,ridge['selected']['validation'],'ridge_sweep_v1','Regularization helped only a little.'),stage('ResNet18 · MLP',6396,mlp['selected']['validation'],'mlp_v1','Training median 45.4 km versus validation 251.1 km: substantial overfitting.'),stage('ResNet18 · partial fine-tuning',6396,resnet['arms']['partial']['selected']['validation'],'resnet_comparison_v1','Improved its matched frozen control (277.9 km), but not the earlier MLP.'),stage('ResNet18 · tuned kNN',6396,knn['selected_by_median'],'knn_sweep_v1','Neighbour count and aggregation matter.'),stage('StreetCLIP · 1-NN',6396,clip['selected_knn_by_median'],'streetclip_v1','The representation package made the largest step forward.'),stage('StreetCLIP · hard geographic gate',6396,hybrid['selected_by_median'],'hybrid_geolocation_v1','A training-only area classifier helped retrieval.'),stage('Expanded · hard gate',26396,expanded_hard,'data_expansion_v2','More reference coverage helped.'),stage('Expanded · soft weighting',26396,soft['selected_by_median'],'soft_weighting_v1','Guide retrieval without discarding entire areas.'),stage('All eligible · soft weighting',58491,full['expanded'],'full_expansion_v1','More than doubling references now gives a modest gain.')]
cohorts=[{'cohort':'Development validation','model':'Latest soft model','references':58491,'n':2000,**full['expanded'],'source':'full_expansion_v1','note':'Reused for development; final-model official-test results are reported separately.'},{'cohort':'Reserved holdout','model':'Previous soft model','references':26396,'n':1000,**hold['scores']['expanded_soft'],'source':'holdout_comparison_v1','note':'Fixed comparison before exposure; uneven geography; not the latest model.'},{'cohort':'Official test','model':'Original hard-gate model','references':6396,'n':1816,**official['scores']['locked_hybrid'],'source':'final_test_v1','note':'Earlier locked model only; not a score for either later soft model.'}]
cohorts.append({'cohort':'Official test · final model','model':'Latest soft model','references':58491,'n':1816,**finaltest['scores'],'source':'full_model_test_v1','note':'Frozen final model; same official-test photos as original model. Previously used test set, no retuning.'})
progress='| Development stage | Training references | Median km | Mean km |\n|---|---:|---:|---:|\n'+'\n'.join(f"| {s['label']} | {s['references']:,} | {s['median']:.1f} | {s['mean']:.1f} |" for s in stages)
cohort_table='| Evaluation cohort | Exact model | References | Images | Median / mean km |\n|---|---|---:|---:|---:|\n'+'\n'.join(f"| {s['cohort']} | {s['model']} | {s['references']:,} | {s['n']:,} | {s['median_km']:.1f} / {s['mean_km']:.1f} |" for s in cohorts)
path=ROOT/'main.ipynb';nb=nbformat.read(path,4);code_before=[hashlib.sha256(c.source.encode()).hexdigest() for c in nb.cells if c.cell_type=='code']
nb.cells[0].source=f'''# Visual geolocation in mainland Spain

Predict WGS84 coordinates from one street-level photo, using pixels only at query time.

**Current position — 16 December 2026:** the deployed predictor uses frozen StreetCLIP features, 60 learned geographic areas, soft geographic ranking (λ=0.005), five retrieved references and a weighted geographic medoid. It has **58,491 training references**. The classroom game runs predictions live on the laptop, with Vercel/Supabase coordinating players and reveals.

**Latest model: 36.5 km median / 120.0 km mean on 2,000 reused development-validation photos.** Within 25 km: 42.05%; within 100 km: 68.55%. A large failure tail remains (P90 390.6 km). The frozen latest model has now also been evaluated on all 1,816 official-test photos: **{finaltest['scores']['median_km']:.1f} km median / {finaltest['scores']['mean_km']:.1f} km mean**. This previously used test set is not a new untouched evaluation.

## Keep evaluation identities separate

'''+cohort_table+'''

These cohorts differ in geography and sampling. Their absolute scores are not interchangeable. The 21.2 km holdout median belongs to the **previous 26,396-reference soft model**; the 99.7 km official-test median belongs to the **original hard-gate model**. The reserved holdout has already been inspected. The final model now has its own official-test result on the same 1,816 photos as the original model. The official test was previously evaluated and some photos were used in demos; it is not pristine unseen evidence. No fitting or tuning was performed for this final evaluation.

## Presentation reading path

Read the experimental progression below, the detailed experiments in sections 5–6, and the final inference explanation in section 7. This notebook reads saved artifacts; Run All does not download data, fit models or score new images. Experiments preserve their historical state at the time they were run; later sections record subsequent milestones.

[Live explanation page](https://donde-game.vercel.app/how-it-works) · [Presenter guide](docs/PRESENTATION_GUIDE.md) · [Plan](docs/PLAN.md) · [Predictor interface](docs/PREDICTOR.md) · [Game setup](game/README.md)
'''
heading='## Experimental progression — what changed and what we learned'
story=heading+'\n\nAll rows below use the **same 2,000 development queries**. Hyperparameters and checkpoints were selected on this reused set, so this is a development history, not an unbiased leaderboard. Later reference counts differ. StreetCLIP changes architecture, resolution and pretraining together.\n\n'+progress+'\n\n**Research finding:** representation quality mattered most in these experiments; geographic reasoning and initial data expansion helped further, while the final expansion showed diminishing returns. Partial ResNet fine-tuning helped its matched control but did not solve close localization.\n\nThe later fixed 1,000-image holdout comparison supported both expansion and soft weighting for the 26,396-reference models. Its paired soft-minus-expanded-hard median difference was −6.7 km (approximate 95% interval −9.9 to −3.5 km). This does not evaluate the 58,491-reference model.\n\n**Scope actually completed:** constant/ridge/kNN/MLP models, one controlled ResNet partial fine-tuning comparison, StreetCLIP retrieval, geographic gating, soft ranking and data-size comparisons. Planned raw-pixel/PCA and from-scratch CNN baselines were not run. Optuna was not used.\n'
existing=next((c for c in nb.cells if c.cell_type=='markdown' and c.source.startswith(heading)),None)
if existing:existing.source=story
else:nb.cells.insert(1,nbformat.v4.new_markdown_cell(story))
for c in nb.cells:
    if c.cell_type=='markdown' and c.source.startswith('### Experiment register'):
        c.source='### Experiment register\n\nSee the [experimental progression](#Experimental-progression-—-what-changed-and-what-we-learned) for the consolidated development table. The sections below preserve the original experiment protocols and saved outputs; later evaluations are labelled by cohort and model identity.'
    if c.cell_type=='markdown' and c.source.startswith('## Notebook guide'):
        c.source='''## Notebook guide

1. [Setup](#1.-Setup-and-saved-artifacts)
2. [Data and pilot coverage](#2.-Data-and-pilot-coverage)
3. [Download benchmark](#3.-Download-benchmark)
4. [CNN extraction](#4.-CNN-embeddings-and-extraction-benchmark)
5. [Prediction experiments: baselines → neural heads → retrieval → StreetCLIP → geographic gates](#5.-Coordinate-modeling)
6. [Evaluation and subsequent improvements: official test → expansion → soft weighting → reserved holdout → full expansion](#6.-Evaluation-and-error-analysis)
7. [Final predictor and game](#7.-Final-predictor-and-classroom-game)
8. [Reproduction and progress](#8.-Reproduction-and-progress)
'''
    if c.cell_type=='markdown' and c.source.startswith('## 5. Coordinate modeling'):
        c.source=c.source.replace('Coordinates remain the primary output. Regions/H3 remain a fallback to evaluate later if needed. No formulation or split was selected using these model scores.','Coordinates remain the primary output. The study began with direct coordinate predictors, then moved to retrieval and training-only geographic clusters. H3 was not used. This section starts with the original fixed baselines; later subsections describe development-selected configurations.')
    if c.cell_type=='markdown' and c.source.startswith('## 7. Reproduction and progress'):c.source=c.source.replace('## 7.','## 8.',1)
    if c.cell_type=='markdown' and c.source.startswith('## 8. All-eligible mainland expansion'):c.source=c.source.replace('## 8.','###',1)
# Move the last expansion and its existing display cell before reproduction; no code order changes relative to other code cells.
full_index=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('### All-eligible mainland expansion'))
full_cells=nb.cells[full_index:full_index+2];del nb.cells[full_index:full_index+2]
repro=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 8. Reproduction'))
nb.cells[repro:repro]=full_cells
final='''## 7. Final predictor and classroom game

**Training:** freeze the pinned StreetCLIP vision encoder (336-pixel preprocessing, 768 features). On training coordinates projected to AEQD kilometres, fit KMeans with 60 clusters. Fit a training-only StandardScaler and multinomial logistic regression from image embeddings to those cluster labels. The 60 areas are learned clusters, not administrative communities or evaluation blocks. Store raw reference embeddings, their cluster labels and WGS84 coordinates.

**Inference:** encode the query pixels; use standardized features only for the area classifier. Compute cosine similarity against all 58,491 raw reference embeddings. Rank every reference by `cosine_similarity + 0.005 × log(max(P(reference_area | query), 1e-12))`. There is no hard top-three-area exclusion in the final model. Keep the top five. Geographic probabilities affect ranking, while medoid weights use original inverse cosine distances.

**Location selection:** normalize inverse-distance weights. If any cosine distances are exactly zero, distribute weight only among zero-distance neighbours. Choose the retrieved training point minimizing the weighted sum of haversine distances to the five neighbours. This weighted geographic medoid is an actual reference location, not the average of their coordinates and not necessarily the first match. A 1 km evaluation buffer therefore imposes a 1 km minimum possible error on this retrieval predictor.

**Game:** three rounds, one photo each, sampled randomly without replacement from all 1,816 mainland official-test photos. Phones and the projected host view use Vercel; Supabase stores shared state. An outbound laptop worker receives the photo, runs the model live, and returns a prediction and five reference previews. Truth remains in server scoring and never enters prediction. Reveal shows player/model/true pins and optional numbered reference pins. The model stays frozen and test photos are excluded from training references; three demonstration rounds are not a population-level accuracy estimate.

[How it works](https://donde-game.vercel.app/how-it-works) · [Presenter guide and questions](docs/PRESENTATION_GUIDE.md) · [Game setup](game/README.md)
'''
nb.cells=[c for c in nb.cells if not(c.cell_type=='markdown' and (c.source.startswith('## Classroom game —') or c.source.startswith('## 7. Final predictor')))]
repro=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 8. Reproduction'));nb.cells.insert(repro,nbformat.v4.new_markdown_cell(final))
# Add a read-only summary of the final model's own test evaluation.
final_scores=finaltest['scores'];delta=finaltest['paired_latest_minus_original']['median_km'];interval=delta['bootstrap_95_percent_interval']
test_summary=f'''### Final frozen-model official-test evaluation

The exact deployed **58,491-reference soft model** was evaluated on all **1,816 mainland official-test photos**, with no refitting, tuning or outcome-based exclusions. It achieved **{final_scores['median_km']:.1f} km median / {final_scores['mean_km']:.1f} km mean**; P90 **{final_scores['p90_km']:.1f} km**. Within 25 / 50 / 100 km: **{100*final_scores['within_25_km']:.2f}% / {100*final_scores['within_50_km']:.2f}% / {100*final_scores['within_100_km']:.2f}%**.

On these identical test photos, the original 6,396-reference hard-gate model had a 99.7 km median. The final-minus-original median difference is **{delta['latest_minus_original']:.1f} km**, approximate paired sequence-group bootstrap 95% interval **[{interval[0]:.1f}, {interval[1]:.1f}] km** (1,000 resamples). This compares complete pipelines with different reference coverage; it is not an isolated soft-weighting ablation.

**Prior use:** this official test was already scored for the original model, and a few photos were used in live demonstrations. The model was frozen before this run, but this is not a pristine untouched test. The reserved holdout also remains previously exposed. No test-result-driven changes were made.

**Verification:** all 2,000 saved development coordinates reproduced before scoring; all test errors independently recomputed; no shared training/test IDs or capture sequences; minimum reference separation above 1 km; saved model hash unchanged. Predictions use checksum-verified cached features from the same pinned encoder as live inference. Encoding is excluded from reported inference timing.

![Final versus original model on the same official-test set](results/full_model_test_v1/test_comparison.png)

[Full report](results/full_model_test_v1/README.md) · [Metrics and regional breakdown](results/full_model_test_v1/metrics.json) · [Per-photo predictions](results/full_model_test_v1/predictions.csv) · [Frozen evaluation protocol](results/full_model_test_v1/protocol.json)
'''
nb.cells=[c for c in nb.cells if not(c.cell_type=='markdown' and c.source.startswith('### Final frozen-model official-test evaluation'))]
final_index=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## 7. Final predictor'))
nb.cells.insert(final_index,nbformat.v4.new_markdown_cell(test_summary))
# Moving the late expansion crosses only markdown: all original computation source/order remains unchanged.
code_after=[hashlib.sha256(c.source.encode()).hexdigest() for c in nb.cells if c.cell_type=='code'];assert code_after==code_before
nbformat.validate(nb);nbformat.write(nb,path)
# A presentation figure, directly derived from saved metrics.
fig,ax=plt.subplots(figsize=(12,7.3),layout='constrained');fig.patch.set_facecolor('#f5f3eb');ax.set_facecolor('#f5f3eb')
y=np.arange(len(stages));ax.barh(y,[s['median'] for s in stages],color=['#496c60']*(len(stages)-1)+['#ef6b35'],height=.65)
ax.set_yticks(y,[f"{s['label']}  ·  {s['references']:,}" for s in stages],fontsize=10);ax.invert_yaxis();ax.set_xlabel('Median geographic error (km) · lower is better');ax.set_title('The development journey',loc='left',fontsize=20,pad=16);ax.set_xlim(0,365)
for i,s in enumerate(stages):ax.text(s['median']+4,i,f"{s['median']:.1f}",va='center',fontsize=10)
ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);fig.savefig(D/'progression.png',dpi=180);plt.close(fig)
for name,source in [('soft-sweep.png','soft_weighting_v1/sweep.png'),('expansion.png','data_expansion_v2/learning_curve.png'),('latest-errors.png','full_expansion_v1/development_comparison.png'),('final-test.png','full_model_test_v1/test_comparison.png'),('mlp-overfit.png','embedding_comparison_v1/diagnostics.png')]:shutil.copyfile(ROOT/'results'/source,D/name)
# Replay one median-error development example, outside the live game's gallery.
rows=csvrows(ROOT/'results/full_expansion_v1/validation_predictions.csv');pred=np.load(ROOT/'results/full_expansion_v1/validation_predictions.npz');train=csvrows(ROOT/'results/full_expansion_v1/training_manifest.csv')
gallery={r['sourceId'] for r in json.loads((ROOT/'game/gallery.server.json').read_text())};order=sorted(range(len(rows)),key=lambda i:abs(float(rows[i]['error_km'])-full['expanded']['median_km']));i=next(i for i in order if rows[i]['id'] not in gallery);row=rows[i]
refs=pred['neighbor_training_rows'][i];dist=pred['neighbor_cosine_distances'][i];ll=np.array([[float(train[j]['latitude']),float(train[j]['longitude'])] for j in refs]);r=np.radians(ll);hav=np.sin((r[:,None,0]-r[None,:,0])/2)**2+np.cos(r[:,None,0])*np.cos(r[None,:,0])*np.sin((r[:,None,1]-r[None,:,1])/2)**2;pair=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)));w=(dist==0).astype(float) if np.any(dist==0) else 1/np.maximum(dist,np.finfo(float).tiny);w/=w.sum();objective=pair@w;selected=int(np.argmin(objective));assert np.allclose(ll[selected],pred['predicted_latlon'][i],atol=1e-10,rtol=0)
pkg=joblib.load(ROOT/'data/models/full_expansion_v1.joblib');features=np.load(ROOT/'data/embeddings/pilot_streetclip.npy',mmap_mode='r');proba=pkg['area_model']['classifier'].predict_proba(features[int(pred['validation_pilot_rows'][i])][None].astype(float))[0];classes=pkg['area_model']['classifier'].classes_;labels=pkg['area_model']['training_labels']
def export(source_id,name):
    with Image.open(ROOT/'data/images/train'/f'{source_id}.jpg') as im:rgb=Image.frombytes('RGB',im.size,im.convert('RGB').tobytes())
    rgb.thumbnail((1100,1100));rgb.save(D/name,format='JPEG',quality=88,optimize=True)
export(row['id'],'example-query.jpg');example={'selection':'Development query closest to the latest median error, excluding live-game gallery; illustrative saved result.','queryImage':'/research/example-query.jpg','queryId':row['id'],'truth':{'latitude':float(row['true_latitude']),'longitude':float(row['true_longitude'])},'prediction':{'latitude':float(row['pred_latitude']),'longitude':float(row['pred_longitude'])},'errorKm':float(row['error_km']),'references':[]}
for rank,j in enumerate(refs):
    ref=train[j];prob=float(proba[int(np.searchsorted(classes,labels[j]))]);export(ref['id'],f'example-ref-{rank+1}.jpg');example['references'].append({'rank':rank+1,'image':f'/research/example-ref-{rank+1}.jpg','referenceId':ref['id'],'latitude':float(ref['latitude']),'longitude':float(ref['longitude']),'similarity':float(1-dist[rank]),'areaProbability':prob,'score':float(1-dist[rank]+.005*np.log(max(prob,1e-12))),'weight':float(w[rank]),'medoidObjectiveKm':float(objective[rank]),'selected':rank==selected})
excerpt_patterns=[('The split','### Frozen buffered validation split'),('The representation','### StreetCLIP embedding-engine'),('Soft weighting','### Soft geographic weighting'),('The held-out check','### Reserved-holdout comparison')]
excerpts=[]
for title,pattern in excerpt_patterns:
    cell=next(c for c in nb.cells if c.cell_type=='markdown' and c.source.startswith(pattern));paragraphs=cell.source.split('\n\n');text=next((s for s in paragraphs[1:] if s.strip() and not s.startswith('|')),paragraphs[-1]);excerpts.append({'title':title,'section':paragraphs[0].lstrip('# '),'text':text})
sources={s['source'] for s in stages}|{s['source'] for s in cohorts};data={'updated':'16 December 2026','stages':stages,'cohorts':cohorts,'finalTest':finaltest,'example':example,'excerpts':excerpts,'sources':{name:{'path':f'project/results/{name}/metrics.json','sha256':sha(ROOT/'results'/name/'metrics.json')} for name in sorted(sources)}}
(ROOT/'game/research.generated.json').write_text(json.dumps(data,indent=2)+'\n')
print('Notebook refreshed without changing original code cells; research figures, excerpts and median example exported.')
