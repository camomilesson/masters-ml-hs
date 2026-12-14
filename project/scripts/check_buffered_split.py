"""Trial 80/20 region-stratified image split; remove training within 1 km of validation."""
import csv,hashlib,json,math,os
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SEED=20261211; BUFFER_KM=1.0; EARTH_RADIUS_KM=6371.0088

def nearest(a,b):
    result=[]
    for start in range(0,len(a),256):
        x=a[start:start+256]
        hav=np.sin((x[:,None,0]-b[None,:,0])/2)**2 + np.cos(x[:,None,0])*np.cos(b[None,:,0])*np.sin((x[:,None,1]-b[None,:,1])/2)**2
        result.extend((2*EARTH_RADIUS_KM*np.arcsin(np.sqrt(np.clip(hav,0,1)))).min(axis=1))
    return np.array(result)

def main():
    source=ROOT/'audit/pilot_manifest.csv'
    with source.open(newline='') as f: rows=list(csv.DictReader(f))
    n=len(rows); assert n==10000
    regions=np.array([r['region'] for r in rows]); names=sorted(set(regions))
    # Largest remainders allocate exactly 2,000 validation photos proportionally by region.
    quotas={name:0.2*int((regions==name).sum()) for name in names}
    counts={name:math.floor(q) for name,q in quotas.items()}
    target=round(n*.2)
    for name in sorted(names,key=lambda name:(-(quotas[name]-counts[name]),name))[:target-sum(counts.values())]: counts[name]+=1
    rng=np.random.default_rng(SEED); vi=[]
    for name in names: vi.extend(rng.choice(np.flatnonzero(regions==name),size=counts[name],replace=False))
    vi=np.sort(vi); isval=np.zeros(n,dtype=bool);isval[vi]=True;candidate=np.flatnonzero(~isval)
    ll=np.radians(np.array([[float(r['latitude']),float(r['longitude'])] for r in rows]))
    before=nearest(ll[candidate],ll[vi]); keep=before>=BUFFER_KM
    ti=candidate[keep];excluded=candidate[~keep]
    after=nearest(ll[vi],ll[ti]);assert before[keep].min()>=1 and after.min()>=1
    assert len(set(ti)&set(vi))==0
    assert len({r['sequence'] for r in rows})==n
    statuses=np.full(n,'excluded_buffer',dtype=object);statuses[ti]='train';statuses[vi]='validation'
    distance=np.full(n,np.nan);distance[candidate]=before
    valdistance=np.full(n,np.nan);valdistance[vi]=after
    output=ROOT/'audit/trial_80_20_1km.csv'
    with output.open('w',newline='') as f:
        fields=['pilot_row','id','latitude','longitude','region','sequence','split','nearest_validation_km','nearest_retained_train_km']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,r in enumerate(rows):
            writer.writerow({'pilot_row':i,**{k:r[k] for k in ('id','latitude','longitude','region','sequence')},'split':statuses[i],'nearest_validation_km':'' if isval[i] else f'{distance[i]:.9f}','nearest_retained_train_km':f'{valdistance[i]:.9f}' if isval[i] else ''})
    per_region={name:{'pilot':int((regions==name).sum()),'validation':int((regions[vi]==name).sum()),'train_before_buffer':int((regions[candidate]==name).sum()),'train_after_buffer':int((regions[ti]==name).sum()),'excluded_buffer':int((regions[excluded]==name).sum())} for name in names}
    result={'status':'trial; not yet adopted as final validation protocol','seed':SEED,'method':'80/20 individual-image sampling, proportional allocation by autonomous community (largest remainders), random within region; no whole cells held out','source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'buffer_km':BUFFER_KM,'distance':'spherical haversine; mean Earth radius 6371.0088 km','pilot':n,'validation':len(vi),'train_before_buffer':len(candidate),'train_after_buffer':len(ti),'excluded_buffer':len(excluded),'lost_fraction_of_candidate_train':len(excluded)/len(candidate),'retained_fraction_of_candidate_train':len(ti)/len(candidate),'minimum_distance_before_buffer_km':float(before.min()),'minimum_distance_after_buffer_km':float(after.min()),'validation_nearest_retained_train_km':{str(p):float(np.percentile(after,p)) for p in (0,25,50,75,95,100)},'per_region':per_region}
    (ROOT/'audit/trial_80_20_1km.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    points=np.degrees(ll)
    for indices,label,color,size,alpha in [(excluded,f'Excluded: {len(excluded):,}','#b6bac0',9,.6),(ti,f'Train: {len(ti):,}','#176e9e',6,.5),(vi,f'Validation: {len(vi):,}','#de791a',8,.65)]:
        axes[0].scatter(points[indices,1],points[indices,0],s=size,c=color,label=label,alpha=alpha,linewidths=0,rasterized=True)
    axes[0].set(xlabel='Longitude',ylabel='Latitude',title='Individual photos; no whole areas held out');axes[0].set_aspect(1/math.cos(math.radians(40)));axes[0].legend(fontsize=9,loc='lower left')
    axes[1].hist(after,bins=40,color='#176e9e',alpha=.85)
    axes[1].axvline(1,c='#de791a',linestyle='--',label='1 km minimum')
    axes[1].set(xlabel='Nearest retained training photo (km)',ylabel='Validation photos',title='Separation after removing close training photos');axes[1].legend()
    fig.suptitle(f'Trial 80/20 split + 1 km buffer · {len(excluded):,} training photos excluded',fontsize=15)
    fig.savefig(ROOT/'audit/trial_80_20_1km.png',dpi=180)
if __name__=='__main__': main()
