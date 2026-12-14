"""Metadata-only sampling audit; no images or holdout predictions are used."""
import json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,read_csv
D=ROOT/'results/data_expansion_v2';split=read_csv(ROOT/'audit/split_v1.csv');extra=read_csv(D/'additional_training.csv');hold=read_csv(D/'fresh_holdout.csv');old=[r for r in split if r['split']=='train'];val=[r for r in split if r['split']=='validation']
def ll(rows):return np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])
report={'training':{}}
for n in [6396,16396,26396]:
 rows=(old+extra)[:n];counts=Counter(r['sequence'] for r in rows);distance=BallTree(np.radians(ll(rows)),metric='haversine').query(np.radians(ll(val)),k=1)[0][:,0]*6371.0088
 report['training'][str(n)]={'unique_sequences':len(counts),'images_per_sequence_histogram':dict(sorted(Counter(counts.values()).items())),'regions':dict(sorted(Counter(r['region'] for r in rows).items())),'validation_nearest_reference_median_km':float(np.median(distance)),'validation_nearest_reference_mean_km':float(np.mean(distance))}
report['fresh_holdout_regions']=dict(sorted(Counter(r['region'] for r in hold).items()));report['holdout_policy']='metadata audit only; no feature/model/prediction examination';(D/'sampling_audit.json').write_text(json.dumps(report,indent=2))
fig,axes=plt.subplots(1,3,figsize=(14,5),sharex=True,sharey=True)
for ax,rows,title in zip(axes,[old,old+extra,hold],['Original6,396 training references','Expanded26,396 training references','Reserved1,000-image holdout']):
 c=ll(rows);ax.scatter(c[:,1],c[:,0],s=2,alpha=.4);ax.set_title(title);ax.set_xlabel('Longitude');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.2)
axes[0].set_ylabel('Latitude');fig.suptitle('Spatial sampling audit (metadata only)');fig.tight_layout();fig.savefig(D/'sampling_map.png',dpi=150);plt.close(fig);print(json.dumps(report,indent=2))
