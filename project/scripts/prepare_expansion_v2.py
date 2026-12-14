"""Freeze fresh holdout and nested training expansion before downloading or scoring."""
import csv,json,random,math
from collections import defaultdict,Counter
from datetime import datetime,timezone
import numpy as np
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,read_csv,sha
D=ROOT/'results/data_expansion_v2';D.mkdir(exist_ok=True)
if (D/'protocol.json').exists():raise FileExistsError('Expansion already frozen')
rng=random.Random(20261212);meta=read_csv(ROOT/'data/metadata/train_mainland.csv');pilot=read_csv(ROOT/'audit/pilot_manifest.csv');split=read_csv(ROOT/'audit/split_v1.csv');archive={r['id']:r for r in read_csv(ROOT/'data/metadata/train_download.csv')}
def coords(rows):return np.radians([[float(r['latitude']),float(r['longitude'])] for r in rows])
def roundrobin(rows,n,counts=None,cap=1):
 cells=defaultdict(list)
 for r in rows:cells[(math.floor(float(r['latitude'])*4),math.floor(float(r['longitude'])*4))].append(r)
 for v in cells.values():rng.shuffle(v)
 keys=sorted(cells);rng.shuffle(keys);out=[];counts=Counter() if counts is None else counts.copy()
 while len(out)<n:
  before=len(out)
  for key in keys:
   v=cells[key]
   while v and counts[v[-1]['sequence']]>=cap:v.pop()
   if v:
    r=v.pop();out.append(r);counts[r['sequence']]+=1
   if len(out)==n:break
  if len(out)==before:raise RuntimeError(f'Only {len(out)} eligible images for requested {n}')
 return out
pilotseq={r['sequence'] for r in pilot};pilotids={r['id'] for r in pilot}
# Fresh holdout is buffered against every previously used pilot image.
near=BallTree(coords(pilot),metric='haversine').query(coords(meta),k=1)[0][:,0]*6371.0088
eligible=[r for r,dist in zip(meta,near) if r['sequence'] not in pilotseq and dist>=1]
holdout=roundrobin(eligible,1000);hs={r['sequence'] for r in holdout}
validation=[r for r in split if r['split']=='validation'];training=[r for r in split if r['split']=='train'];blockedseq={r['sequence'] for r in split if r['split']!='train'}|hs
held=validation+holdout;dist=BallTree(coords(held),metric='haversine').query(coords(meta),k=1)[0][:,0]*6371.0088
available=[r for r,km in zip(meta,dist) if r['id'] not in pilotids and r['sequence'] not in blockedseq and km>=1]
# Prefer unseen capture sequences, then fill with capped sequence diversity.
fresh=roundrobin([r for r in available if r['sequence'] not in pilotseq],min(7000,len({r['sequence'] for r in available if r['sequence'] not in pilotseq})))
used={r['id'] for r in fresh};counts=Counter(r['sequence'] for r in training+fresh)
extra=fresh+roundrobin([r for r in available if r['id'] not in used],20000-len(fresh),counts,4)
assert len({r['id'] for r in extra})==20000
trainseq={r['sequence'] for r in training+extra};assert not trainseq&{r['sequence'] for r in held}
minimum=BallTree(coords(held),metric='haversine').query(coords(training+extra),k=1)[0].min()*6371.0088;assert minimum>=1
fields=['id','latitude','longitude','region','sequence','archive','name','compressed','uncompressed','offset','method','crc']
def save(name,rows):
 with (D/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:w.writerow({k:(archive[r['id']]|r)[k] for k in fields})
save('additional_training.csv',extra);save('fresh_holdout.csv',holdout);save('download_manifest.csv',extra+holdout)
protocol={'frozen_utc':datetime.now(timezone.utc).isoformat(),'seed':20261212,'status':'fresh holdout reserved; do not score before development selection is frozen','old_split_sha256':sha(ROOT/'audit/split_v1.csv'),'additional_training':20000,'fresh_holdout':1000,'training_sizes':[6396,16396,26396],'development_validation':2000,'corpus_sizes_including_original_pilot':[10000,20000,30000],'selection':'0.25 degree spatial round robin; prefer unseen sequences, max4 training images per sequence including existing references','fresh_holdout_selection':'1000 unique new sequences, spatial round robin, >=1 km from every original pilot image; all their sequences excluded from training','training_buffer':'at least1km from both original validation and fresh holdout','minimum_training_to_any_heldout_km':float(minimum),'maximum_training_images_per_sequence':max(Counter(r['sequence'] for r in training+extra).values()),'training_unique_sequences':len(trainseq),'eligible_additional_images':len(available),'download_manifest_sha256':sha(D/'download_manifest.csv'),'fresh_holdout_sha256':sha(D/'fresh_holdout.csv'),'additional_training_sha256':sha(D/'additional_training.csv'),'jpeg_bytes_to_download':sum(int(archive[r['id']]['uncompressed']) for r in extra+holdout),'experiment':'same frozen StreetCLIP; fixed K60/top3/k5 weighted medoid retrained at each nested size, plus unrestricted1NN and k10medoid; compare only on original development validation','primary_comparison':'development median km, mean and within25/50/100 secondary; no official test rescoring','limitations':['Fresh holdout comes from same source, not a new independent collection; external encoder overlap unknown.','Larger pools include repeated sequences, unlike the original pilot; size and within-sequence diversity effects are not separated.']}
(D/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol,indent=2))
