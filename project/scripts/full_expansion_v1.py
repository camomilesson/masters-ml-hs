"""Frozen all-eligible mainland expansion; only development validation is scored.

Stages are resumable. Existing artifacts are verified and never overwritten.
"""
import csv,json,os,sys,time,subprocess,warnings
from datetime import datetime,timezone
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[1]/'.cache/huggingface'))
import numpy as np
from sklearn.neighbors import BallTree
from experiment_utils import ROOT,read_csv,sha,load_data,metrics,geographic_errors
D=ROOT/'results/full_expansion_v1'
D.mkdir(exist_ok=True)
def write(name,value):
    p=D/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)
def coords(rows):return np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])
def savecsv(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
    if (D/'protocol.json').exists():return
    sources={'source':'data/metadata/train_mainland.csv','archive':'data/metadata/train_download.csv','split':'audit/split_v1.csv','holdout':'results/data_expansion_v2/fresh_holdout.csv','test':'results/final_test_v1/test_manifest.csv'}
    meta=read_csv(ROOT/sources['source']);split=read_csv(ROOT/sources['split'])
    groups={'development':[r for r in split if r['split']=='validation'],'reserved_holdout':read_csv(ROOT/sources['holdout']),'official_test':read_csv(ROOT/sources['test'])}
    held=sum(groups.values(),[]);seq={r['sequence'] for r in held};ids={r['id'] for r in held}
    dist=BallTree(np.radians(coords(held)),metric='haversine').query(np.radians(coords(meta)),k=1)[0][:,0]*6371.0088
    eligible=[r for r,km in zip(meta,dist) if r['id'] not in ids and r['sequence'] not in seq and km>=1]
    old=[r for r in split if r['split']=='train']+read_csv(ROOT/'results/data_expansion_v2/additional_training.csv')
    oldids={r['id'] for r in old};allowed={r['id'] for r in eligible};assert oldids<=allowed
    byid={r['id']:r for r in eligible};rows=[byid[r['id']] for r in old]+sorted([r for r in eligible if r['id'] not in oldids],key=lambda r:r['id'])
    archive={r['id']:r for r in read_csv(ROOT/sources['archive'])}
    fields=['id','latitude','longitude','region','sequence','archive','name','compressed','uncompressed','offset','method','crc']
    manifest=[{k:(archive[r['id']]|r)[k] for k in fields} for r in rows]
    savecsv('training_manifest.csv',manifest);savecsv('download_manifest.csv',manifest)
    geometry={}
    for name,g in groups.items():
        ds=BallTree(np.radians(coords(g)),metric='haversine').query(np.radians(coords(rows)),k=1)[0][:,0]*6371.0088
        assert ds.min()>=1 and not ({r['sequence'] for r in rows}&{r['sequence'] for r in g})
        geometry[name]={'images':len(g),'minimum_training_gap_km':float(ds.min()),'shared_ids':0,'shared_sequences':0}
    protected=['data/models/soft_weighting_v1.joblib','data/models/final_geolocation_v1.joblib','results/holdout_comparison_v1/metrics.json','results/final_test_v1/metrics.json']
    write('protocol.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),'source_hashes':{k:sha(ROOT/v) for k,v in sources.items()},'training_manifest_sha256':sha(D/'training_manifest.csv'),'download_manifest_sha256':sha(D/'download_manifest.csv'),'source_images':len(meta),'training_images':len(rows),'existing_references':len(old),'additional_references':len(rows)-len(old),'geometry':geometry,'settings':{'clusters':60,'lambda':.005,'k':5,'classifier_C':1,'seed':20261211,'cluster_n_init':10,'classifier_max_iter':1000,'classifier_tol':1e-4},'policy':'All eligible official-training mainland images, no sequence cap. Hold out entire evaluation sequences and >=1km from all evaluation photos. No new evaluation photos selected. Score development only; no tuning. Training-set growth also changes view diversity.','protected_hashes':{p:sha(ROOT/p) for p in protected},'evaluation':'Existing 2000-image development validation only; both other evaluations remain unscored. Previously exposed evaluation history remains disclosed.'})
    print('FROZEN',len(rows),'training references',flush=True)
def extract():
    import torch
    from PIL import Image
    from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
    os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
    rows=read_csv(D/'training_manifest.csv');protocol=json.loads((D/'protocol.json').read_text());assert sha(D/'training_manifest.csv')==protocol['training_manifest_sha256']
    target=ROOT/'data/embeddings/full_expansion_v1_streetclip.npy';partial=target.with_suffix('.partial.npy')
    if (D/'extraction.json').exists():assert sha(target)==json.loads((D/'extraction.json').read_text())['embedding_sha256'];return
    revision=json.loads((ROOT/'results/streetclip_v1/model_provenance.json').read_text())['revision']
    progress=D/'extraction_progress.json'
    if progress.exists():
        state=json.loads(progress.read_text());assert state['manifest_sha256']==sha(D/'training_manifest.csv') and state['revision']==revision
        done=state['completed'];elapsed=state['elapsed_seconds'];arr=np.lib.format.open_memmap(partial,mode='r+')
    else:
        arr=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(len(rows),768));d=load_data()
        pilot=ROOT/'data/embeddings/pilot_streetclip.npy';extra=ROOT/'data/embeddings/expansion_v2_streetclip.npy'
        assert sha(pilot)==json.loads((ROOT/'results/streetclip_v1/extraction.json').read_text())['embedding_sha256']
        assert sha(extra)==json.loads((ROOT/'results/data_expansion_v2/extraction.json').read_text())['embedding_sha256']
        arr[:6396]=np.load(pilot)[d['ti']];arr[6396:26396]=np.load(extra);done=26396;elapsed=0
    torch.set_num_threads(6);device='mps' if torch.backends.mps.is_available() else 'cpu'
    model=CLIPVisionModelWithProjection.from_pretrained('geolocal/StreetCLIP',revision=revision,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
    processor=CLIPImageProcessor.from_pretrained('geolocal/StreetCLIP',revision=revision,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    started=time.perf_counter()
    for offset in range(done,len(rows),16):
        images=[]
        for r in rows[offset:offset+16]:
            image_path=ROOT/'data/images/train'/f"{r['id']}.jpg"
            deadline=time.monotonic()+300
            while not image_path.exists():
                if time.monotonic()>deadline or (DOWNLOAD_PROC is not None and DOWNLOAD_PROC.poll() is not None):raise RuntimeError(f'Missing downloaded image {r["id"]}')
                time.sleep(1)
            import zlib,io
            raw=image_path.read_bytes();assert len(raw)==int(r['uncompressed']) and zlib.crc32(raw)==int(r['crc'])
            with Image.open(io.BytesIO(raw)) as im:images.append(im.convert('RGB'))
        pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
        with torch.inference_mode():x=model(pixel_values=pixels).image_embeds.cpu().numpy()
        assert np.isfinite(x).all();arr[offset:offset+len(x)]=x;done=offset+len(x)
        if (done-26396)%256==0 or done==len(rows):
            arr.flush();write('extraction_progress.json',{'completed':done,'elapsed_seconds':elapsed+time.perf_counter()-started,'manifest_sha256':sha(D/'training_manifest.csv'),'revision':revision});print('EMBEDDINGS',done,'/',len(rows),flush=True)
    arr.flush();assert np.isfinite(arr).all() and (np.linalg.norm(arr,axis=1)>0).all();del arr;partial.replace(target)
    write('extraction.json',{'shape':[len(rows),768],'dtype':'float32','revision':revision,'reused':26396,'newly_encoded':len(rows)-26396,'elapsed_seconds':elapsed+time.perf_counter()-started,'embedding_sha256':sha(target),'manifest_sha256':sha(D/'training_manifest.csv'),'device':device})
def evaluate():
    import joblib
    from sklearn.cluster import KMeans
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics.pairwise import cosine_distances
    from threadpoolctl import threadpool_limits
    from pyproj import CRS,Transformer
    from knn_sweep import weights
    if (D/'metrics.json').exists():return
    p=json.loads((D/'protocol.json').read_text());cfg=p['settings'];rows=read_csv(D/'training_manifest.csv');ll=coords(rows);d=load_data()
    assert sha(D/'training_manifest.csv')==p['training_manifest_sha256']
    path=ROOT/'data/embeddings/full_expansion_v1_streetclip.npy';assert sha(path)==json.loads((D/'extraction.json').read_text())['embedding_sha256']
    x=np.load(path).astype(float);xv=np.load(ROOT/'data/embeddings/pilot_streetclip.npy')[d['vi']].astype(float);true=d['ll'][d['vi']]
    forward=Transformer.from_crs('EPSG:4326',CRS.from_proj4(d['provenance']['projection']),always_xy=True);xy=np.column_stack(forward.transform(ll[:,1],ll[:,0]))/1000
    fitted=ROOT/'data/models/full_expansion_v1_area.joblib';started=time.perf_counter()
    with threadpool_limits(limits=6):
        if fitted.exists():
            pkg=joblib.load(fitted);assert pkg['protocol_sha256']==sha(D/'protocol.json');cluster=pkg['clusterer'];clf=pkg['classifier'];labels=pkg['training_labels']
        else:
            cluster=KMeans(n_clusters=60,n_init=10,random_state=20261211).fit(xy);labels=cluster.labels_
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=20261211))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);clf.fit(x,labels)
            assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),'Classifier failed convergence; do not silently change settings'
            pkg={'clusterer':cluster,'classifier':clf,'training_labels':labels,'training_images':len(rows),'protocol_sha256':sha(D/'protocol.json')};joblib.dump(pkg,fitted)
        def predict(features,coordinates,area_model):
            preds=[];neighbors=[];distances=[];cl=area_model['classifier'];lab=area_model['training_labels'];cols=np.searchsorted(cl.classes_,lab)
            for offset in range(0,len(xv),64):
                q=xv[offset:offset+64];dist=np.maximum(cosine_distances(q,features),0);prob=cl.predict_proba(q);cost=dist-.005*np.log(np.maximum(prob[:,cols],1e-12))
                ix=np.argpartition(cost,19,axis=1)[:,:20];order=np.argsort(np.take_along_axis(cost,ix,axis=1),axis=1,kind='stable');ix=np.take_along_axis(ix,order,axis=1)[:,:5];cd=np.take_along_axis(dist,ix,axis=1)
                r=np.radians(coordinates[ix]);a=np.sin((r[:,:,None,0]-r[:,None,:,0])/2)**2+np.cos(r[:,:,None,0])*np.cos(r[:,None,:,0])*np.sin((r[:,:,None,1]-r[:,None,:,1])/2)**2
                pair=2*6371.0088*np.arcsin(np.sqrt(np.clip(a,0,1)));choice=np.argmin((pair*weights(cd)[:,None,:]).sum(axis=2),axis=1)
                preds.append(coordinates[ix[np.arange(len(ix)),choice]]);neighbors.append(ix);distances.append(cd)
            return np.concatenate(preds),np.concatenate(neighbors),np.concatenate(distances)
        oldpkg=joblib.load(ROOT/'data/models/soft_weighting_v1.joblib');old,_,_=predict(x[:26396],ll[:26396],oldpkg['area_model'])
        previous=np.load(ROOT/'results/soft_weighting_v1/validation_predictions.npz');j=list(previous['lambdas']).index(.005);assert np.allclose(old,previous['predicted_latlon'][j],atol=1e-10,rtol=0)
        pred,ix,cd=predict(x,ll,pkg)
    np.savez_compressed(D/'validation_predictions.npz',predicted_latlon=pred,baseline_latlon=old,neighbor_training_rows=ix,neighbor_cosine_distances=cd,validation_pilot_rows=d['vi'])
    # Independently recompute geographic errors using scalar math rather than shared evaluator.
    import math
    errors=[]
    for a,b in zip(true,pred):
        la,lo,lb,lob=map(math.radians,[a[0],a[1],b[0],b[1]]);v=math.sin((lb-la)/2)**2+math.cos(la)*math.cos(lb)*math.sin((lob-lo)/2)**2;errors.append(2*6371.0088*math.asin(math.sqrt(min(1,v))))
    assert np.allclose(errors,geographic_errors(true,pred),atol=1e-8,rtol=0)
    # Check ranking and medoid independently on fixed sampled queries.
    for i in np.random.default_rng(20261211).choice(len(xv),30,replace=False):
        q=xv[i];cos=np.maximum(1-x@q/(np.linalg.norm(x,axis=1)*np.linalg.norm(q)),0);pr=clf.predict_proba(q[None])[0];cost=cos-.005*np.log(np.maximum(pr[np.searchsorted(clf.classes_,labels)],1e-12));chosen=np.argsort(cost,kind='stable')[:5];assert np.array_equal(chosen,ix[i])
        pts=ll[chosen];objectives=[sum(float(geographic_errors(pts, np.repeat(point[None],5,axis=0))[j])*weights(cos[chosen][None])[0,j] for j in range(5)) for point in pts];assert np.allclose(pts[np.argmin(objectives)],pred[i])
    for path,digest in p['protected_hashes'].items():assert sha(ROOT/path)==digest
    joblib.dump({'area_model':pkg,'selected_lambda':.005,'k':5,'training_ids':[r['id'] for r in rows],'training_sequences':[r['sequence'] for r in rows],'training_latlon':ll,'embedding_path':'data/embeddings/full_expansion_v1_streetclip.npy','embedding_sha256':sha(ROOT/'data/embeddings/full_expansion_v1_streetclip.npy'),'protocol_sha256':sha(D/'protocol.json')},ROOT/'data/models/full_expansion_v1.joblib')
    result={'training_images':len(rows),'baseline_training_images':26396,'baseline':metrics(geographic_errors(true,old)),'expanded':metrics(np.array(errors)),'evaluation':p['evaluation'],'elapsed_fit_and_evaluation_seconds':time.perf_counter()-started}
    write('verification.json',{'passed':True,'baseline_predictions_reproduced':True,'independent_all2000_distance_checks':True,'independent_ranking_and_medoid_checks':30,'protected_hashes_unchanged':True,'geometry':p['geometry']})
    write('metrics.json',result)
    (D/'README.md').write_text('# All-eligible mainland expansion\n\nFixed StreetCLIP, K60 classifier, soft lambda=0.005, k=5 weighted medoid. No tuning.\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n\nAll held-out IDs and sequences excluded, with >=1km buffers against development, exposed reserved holdout and official test. Only reused development validation scored. More images also change sequence diversity. No independent new generalization claim; original model and evaluations preserved. See protocol.json and verification.json.\n')
    print('COMPLETE',json.dumps(result),flush=True)
DOWNLOAD_PROC=None
if __name__=='__main__':
    prepare()
    DOWNLOAD_PROC=subprocess.Popen([sys.executable,str(ROOT/'scripts/download_expansion_v2.py'),'--result-dir','results/full_expansion_v1','--limit','100000','--workers','12'])
    try:
        extract()
        if DOWNLOAD_PROC.wait()!=0:raise RuntimeError('Download verification failed; evaluation blocked')
        evaluate()
    finally:
        if DOWNLOAD_PROC.poll() is None:DOWNLOAD_PROC.terminate();DOWNLOAD_PROC.wait()
