"""Read saved artifacts only; build explanatory presentation figures (no inference)."""
import os,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from PIL import Image
D=ROOT/'presentation_assets';D.mkdir(exist_ok=True)
def read(path):return json.loads((ROOT/path).read_text())
def csvread(path):return list(csv.DictReader((ROOT/path).open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f8fafc','axes.facecolor':'#f8fafc','text.color':'#122238','axes.labelcolor':'#122238'})
BLUE='#2563eb';TEAL='#0f766e';ORANGE='#e58b24';GREY='#64748b';PURPLE='#7c3aed'
def save(fig,name):fig.savefig(D/name,dpi=160,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
def box(ax,x,y,w,h,text,color=BLUE,size=11):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.02',linewidth=1.5,edgecolor=color,facecolor='white');ax.add_patch(p);ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color='#122238');return p
def arrow(ax,a,b,label=None):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,color=GREY,linewidth=1.5))
 if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.025,label,ha='center',va='bottom',fontsize=9,color=GREY)
# Current implementation: distinguish training from query-time inference.
fig,ax=plt.subplots(figsize=(16,8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.02,.96,'CURRENT SYSTEM · IMPLEMENTED IN EXPERIMENT SCRIPTS',weight='bold',size=19)
box(ax,.02,.69,.14,.12,'Query photo\nRGB → 336 px')
box(ax,.21,.69,.17,.12,'Frozen StreetCLIP\n768-number embedding')
arrow(ax,(.16,.75),(.21,.75))
box(ax,.44,.78,.19,.12,'Area classifier\n60 area probabilities')
box(ax,.44,.58,.19,.12,'Cosine similarity\n26,396 training images')
arrow(ax,(.38,.75),(.44,.84));arrow(ax,(.38,.75),(.44,.64))
box(ax,.70,.67,.26,.15,'Soft ranking\nsimilarity + 0.005 × log P(area)',TEAL,size=12)
arrow(ax,(.63,.84),(.70,.77));arrow(ax,(.63,.64),(.70,.72))
box(ax,.70,.41,.26,.13,'Top 5 ranked references\nGeographic medoid\nWeights: 1 / cosine distance',TEAL,size=10)
arrow(ax,(.83,.67),(.83,.54))
box(ax,.70,.20,.26,.10,'Predicted latitude / longitude\nOne retrieved reference location',TEAL)
arrow(ax,(.83,.41),(.83,.30))
ax.plot([.02,.65],[.42,.42],color='#cbd5e1',linewidth=1)
ax.text(.02,.37,'BUILT BEFORE QUERY TIME',weight='bold',color=GREY,size=12)
box(ax,.02,.17,.28,.13,'Training GPS → 60 geographic clusters\nTraining embeddings → area classifier',PURPLE,size=10)
box(ax,.35,.17,.28,.13,'Cached training features + coordinates\nSame encoder and preprocessing',PURPLE,size=10)
ax.text(.02,.07,'Only the photograph enters the predictor. Query GPS is used later to score predictions, never to choose them.',size=12,color=GREY)
save(fig,'current_pipeline.png')
# Local-only acquisition mechanics.
fig,ax=plt.subplots(figsize=(16,3.8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');ax.text(.02,.9,'DATA PIPELINE · DOWNLOAD THE PHOTOS WE NEED',size=18,weight='bold')
texts=['OSV-5M metadata\nFilter mainland Spain','Spatial sampling\nFreeze IDs / split / buffer','Archive offsets\nLocate each selected JPEG','HTTP byte ranges\nCRC + size verification','Local images\nCached embeddings']
for i,t in enumerate(texts):
 x=.02+i*.199;box(ax,x,.34,.16,.32,t,BLUE if i<3 else TEAL,size=10)
 if i<4:arrow(ax,(x+.16,.5),(x+.199,.5))
ax.text(.02,.13,'98 training archives; individual-image range requests avoid downloading the entire archive collection.',size=12,color=GREY);save(fig,'data_pipeline.png')
# Development trajectory: same validation queries; explicitly distinguish reference counts.
b=read('results/baselines_v1/metrics.json');ridge=read('results/ridge_sweep_v1/metrics.json');mlp=read('results/mlp_v1/metrics.json');res=read('results/resnet_comparison_v1/metrics.json');street=read('results/streetclip_v1/metrics.json');hybrid=read('results/hybrid_geolocation_v1/metrics.json');soft=read('results/soft_weighting_v1/metrics.json');exp=read('results/data_expansion_v2/metrics.json');hold=read('results/holdout_comparison_v1/metrics.json')
entries=[('Constant training location',b['models']['constant_mean']['median_km']),('ResNet18 · 1-NN',b['models']['nearest_neighbor']['median_km']),('ResNet18 · tuned ridge',ridge['selected']['validation']['median_km']),('ResNet18 · small MLP',mlp['selected']['validation']['median_km']),('ResNet18 · partial fine-tuning',res['arms']['partial']['selected']['validation']['median_km']),('StreetCLIP · 1-NN',street['selected_knn_by_median']['median_km']),('StreetCLIP · hard area gate',hybrid['selected_by_median']['median_km']),('More data · same hard gate',soft['hard_baseline']['median_km']),('More data · soft area weighting',soft['selected_by_median']['median_km'])]
fig,ax=plt.subplots(figsize=(13,7));y=np.arange(len(entries));colors=[GREY]*5+[BLUE,BLUE,TEAL,TEAL];ax.barh(y,[v for _,v in entries],color=colors,height=.65);ax.set_yticks(y,[f'{label}  [{"26,396" if i>=7 else "6,396"} training images]' for i,(label,v) in enumerate(entries)]);ax.invert_yaxis();ax.set_xlim(0,355);ax.set_xlabel('Median geographic error (km) · lower is better');ax.set_title('DEVELOPMENT PROGRESS · SAME 2,000 VALIDATION IMAGES',loc='left',pad=18,weight='bold')
for i,(_,v) in enumerate(entries):ax.text(v+3,i,f'{v:.1f}',va='center',weight='bold')
ax.text(0,-.12,'Later configurations were selected using this validation set; these are development scores, not independent test estimates.',transform=ax.transAxes,size=10,color=GREY);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);save(fig,'development_progress.png')
# Diagnostic ceiling versus achievable prediction.
diag=read('results/retrieval_diagnostics_v2/metrics.json');ks=[1,5,20,50,100];fig,ax=plt.subplots(figsize=(11,4.7))
for key,label,color in [('unrestricted','Any reference among visual top-k',BLUE),('top3_area_gate','Any reference after hard area gate',ORANGE)]:
 vals=[100*diag['retrieval'][key][str(k)]['within_25_km'] for k in ks];ax.plot(ks,vals,marker='o',label=label,color=color,linewidth=2)
ax.set(xlabel='Number of candidate neighbours inspected (k)',ylabel='Queries with a candidate within 25 km (%)',ylim=(20,100));ax.set_xscale('log');ax.set_xticks(ks,[str(k) for k in ks]);ax.legend(loc='lower right');ax.grid(alpha=.2);ax.set_title('WHY CHANGE THE RANKING? · ORIGINAL 6,396-REFERENCE VALIDATION',loc='left',weight='bold',pad=15)
fig.text(.1,-.01,'Oracle diagnostic: true query GPS identifies the closest candidate. This is potential, NOT achieved prediction accuracy.',color=GREY,size=10);save(fig,'retrieval_diagnostic.png')
# Fixed holdout comparison and absolute intervals.
fig,axes=plt.subplots(1,3,figsize=(15,5));names=['original_hard','expanded_hard','expanded_soft'];short=['Original\nhard gate','Expanded\nhard gate','Expanded\nsoft weighting']
for ax,key,title,factor in zip(axes,['median_km','mean_km','within_25_km'],['Median error (km) ↓','Mean error (km) ↓','Within 25 km (%) ↑'],[1,1,100]):
 vals=np.array([hold['scores'][n][key] for n in names])*factor;interval=np.array([hold['bootstrap_95_percent_intervals'][n][key] for n in names])*factor
 ax.bar(np.arange(3),vals,color=[GREY,BLUE,TEAL],width=.65);ax.errorbar(np.arange(3),vals,yerr=np.array([vals-interval[:,0],interval[:,1]-vals]),fmt='none',ecolor='#122238',capsize=4);ax.set_xticks(np.arange(3),short);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.set_ylim(0,interval[:,1].max()*1.22)
 for i,v in enumerate(vals):ax.text(i,interval[i,1]+interval[:,1].max()*.04,f'{v:.1f}',ha='center',weight='bold',size=12)
fig.suptitle('RESERVED HOLDOUT · SAME 1,000 QUERIES · FIXED MODELS',weight='bold',size=17);fig.tight_layout(rect=(0,.06,1,.95));fig.text(.03,.015,'Bars: measured results. Whiskers: approximate 95% paired-sequence bootstrap marginal intervals. Uneven geographic coverage.',size=10,color=GREY);save(fig,'holdout_comparison.png')
# Honest qualitative examples: fixed error ranks, not hand-picked successes.
manifest=csvread('results/holdout_comparison_v1/holdout_manifest.csv');records=[r for r in csvread('results/holdout_comparison_v1/predictions.csv') if r['method']=='expanded_soft'];order=np.argsort([float(r['error_km']) for r in records],kind='stable');ranks=[100,500,900];selected=[]
metadata=csvread('data/metadata/train_mainland.csv');bg=np.array([[float(r['latitude']),float(r['longitude'])] for r in metadata]);fig,axes=plt.subplots(3,3,figsize=(14,13),gridspec_kw={'width_ratios':[1.4,1.4,1]})
for ri,rank in enumerate(ranks):
 q=int(order[rank]);r=records[q];selected.append({'holdout_row':q,'id':r['id'],'selected_training_id':r['selected_training_id'],'zero_based_error_rank':rank,'error_km':float(r['error_km'])})
 for ci,image_id in enumerate([r['id'],r['selected_training_id']]):
  with Image.open(ROOT/'data/images/train'/f'{image_id}.jpg') as im:axes[ri,ci].imshow(im.convert('RGB'))
  axes[ri,ci].axis('off');axes[ri,ci].set_title(('Query photo' if ci==0 else 'Selected training reference')+f' · case {ri+1}',size=12)
 ax=axes[ri,2];ax.scatter(bg[::5,1],bg[::5,0],s=.25,color='#cbd5e1',alpha=.5,rasterized=True);true=[float(r['true_longitude']),float(r['true_latitude'])];pred=[float(r['pred_longitude']),float(r['pred_latitude'])];ax.plot([true[0],pred[0]],[true[1],pred[1]],color=ORANGE,linewidth=1.5);ax.scatter(*true,color=TEAL,s=65,label='True query');ax.scatter(*pred,color=ORANGE,s=65,marker='X',label='Model');ax.set(xlim=(-9.8,3.6),ylim=(35.8,44),xlabel='Longitude',ylabel='Latitude');ax.set_aspect(1/np.cos(np.radians(40)));ax.set_title(f'≈{rank/10:.0f}th error percentile\n{float(r["error_km"]):.1f} km error',size=12)
 if ri==0:ax.legend(fontsize=8,loc='lower right')
fig.suptitle('WHAT THE MODEL ACTUALLY RETRIEVES · SOFT MODEL ON RESERVED HOLDOUT',weight='bold',size=16);fig.subplots_adjust(left=.02,right=.98,bottom=.07,top=.90,hspace=.48,wspace=.25);fig.text(.02,.01,'Deterministic examples: sorted-error ranks 100, 500, 900 of 1,000. Background dots show source image locations, not a coastline.',size=10,color=GREY);save(fig,'qualitative_examples.png');(D/'qualitative_examples.json').write_text(json.dumps(selected,indent=2))
# Proposed product, visibly labelled as a concept rather than a built UI.
r=records[int(order[500])];true=np.array([float(r['true_longitude']),float(r['true_latitude'])]);pred=np.array([float(r['pred_longitude']),float(r['pred_latitude'])]);guess=true+np.array([.7,.4]);fig,axes=plt.subplots(1,3,figsize=(15,5))
with Image.open(ROOT/'data/images/train'/f"{r['id']}.jpg") as im:axes[0].imshow(im.convert('RGB'))
axes[0].axis('off');axes[0].set_title('1 · See a photo\nMainland Spain is known',weight='bold')
for i,ax in enumerate(axes[1:],1):
 ax.scatter(bg[::5,1],bg[::5,0],s=.3,color='#cbd5e1',alpha=.5);ax.set(xlim=(-9.8,3.6),ylim=(35.8,44));ax.set_aspect(1/np.cos(np.radians(40)));ax.scatter(*guess,s=100,color=PURPLE,label='Human guess');ax.set_xticks([]);ax.set_yticks([])
 if i==2:ax.scatter(*true,s=100,color=TEAL,label='True location');ax.scatter(*pred,s=100,color=ORANGE,marker='X',label='Model prediction');ax.legend(fontsize=8,loc='lower left')
axes[1].set_title('2 · Place your map pin\nModel answer stays hidden',weight='bold');axes[2].set_title('3 · Reveal and compare\nDistance errors + retrieved image',weight='bold');fig.suptitle('PLANNED DEMO EXPERIENCE · CONCEPT, NOT IMPLEMENTED UI',weight='bold',size=17);fig.tight_layout(rect=(0,.06,1,.95));fig.text(.02,.015,'Uses one actual held-out query/model prediction; the purple human guess is illustrative. Game images must be outside training references.',color=GREY,size=10);save(fig,'planned_demo.png')
# Machine-readable numbers behind new figures.
(D/'figure_sources.json').write_text(json.dumps({'development_progress':entries,'holdout_metrics_source':'results/holdout_comparison_v1/metrics.json','diagnostic_source':'results/retrieval_diagnostics_v2/metrics.json','qualitative_selection':'fixed zero-based sorted error ranks100,500,900; model expanded_soft','product_mockup':'planned UI concept; no app exists yet','created_from_saved_artifacts_only':True},indent=2))
print('Built',len(list(D.glob('*.png'))),'presentation PNGs from saved artifacts.')
