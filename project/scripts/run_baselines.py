"""Three fixed baselines on frozen split_v1; official test data is never loaded."""
import csv,hashlib,json,os,platform,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import joblib,numpy as np,pyproj,sklearn
from pyproj import CRS,Transformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

PROJECTION='+proj=aeqd +lat_0=40 +lon_0=-3 +datum=WGS84 +units=m +no_defs'
MODEL_CONFIG={'constant_mean':{'prediction':'mean of retained training projected coordinates'},'nearest_neighbor':{'neighbors':1,'metric':'cosine','algorithm':'brute'},'ridge':{'alpha':1.0,'fit_intercept':True,'solver':'cholesky','feature_preprocessing':'StandardScaler fitted on retained training only'}}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def geographic_errors(actual,predicted):
    a=np.radians(actual);b=np.radians(predicted)
    h=np.sin((a[:,0]-b[:,0])/2)**2+np.cos(a[:,0])*np.cos(b[:,0])*np.sin((a[:,1]-b[:,1])/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(np.clip(h,0,1)))
def metrics(errors):
    return {'images':len(errors),'median_km':float(np.median(errors)),'mean_km':float(np.mean(errors)),'p90_km':float(np.percentile(errors,90)),**{f'within_{d}_km':float(np.mean(errors<=d)) for d in (25,50,100)}}

def main():
    splitpath=ROOT/'audit/split_v1.csv';split=read(splitpath);record=json.loads((ROOT/'audit/split_v1.json').read_text())
    assert record['status']=='frozen' and sha(splitpath)==record['split_csv_sha256']
    manifest=read(ROOT/'audit/pilot_manifest.csv');ids=read(ROOT/'data/embeddings/pilot_ids.csv')
    assert sha(ROOT/'audit/pilot_manifest.csv')==record['source_manifest_sha256']
    assert [r['id'] for r in split]==[r['id'] for r in manifest]==[r['id'] for r in ids]
    for i,r in enumerate(split):assert int(r['pilot_row'])==i
    features=ROOT/'data/embeddings/pilot_resnet18_imagenet1k_v1.npy'
    X=np.load(features,mmap_mode='r');assert X.shape==(10000,512) and np.isfinite(X).all()
    roles=np.array([r['split'] for r in split]);ti=np.flatnonzero(roles=='train');vi=np.flatnonzero(roles=='validation')
    assert (len(ti),len(vi))==(6396,2000)
    xy_latlon=np.array([[float(r['latitude']),float(r['longitude'])] for r in split])
    assert np.allclose(xy_latlon,[[float(r['latitude']),float(r['longitude'])] for r in ids])
    forward=Transformer.from_crs('EPSG:4326',CRS.from_proj4(PROJECTION),always_xy=True)
    inverse=Transformer.from_crs(CRS.from_proj4(PROJECTION),'EPSG:4326',always_xy=True)
    def project(ll):return np.column_stack(forward.transform(ll[:,1],ll[:,0]))/1000
    def unproject(xy):
        lon,lat=inverse.transform(xy[:,0]*1000,xy[:,1]*1000)
        return np.column_stack([lat,lon])
    ytrain=project(xy_latlon[ti]);assert np.allclose(unproject(ytrain),xy_latlon[ti],atol=1e-8,rtol=0)
    Xtrain=np.array(X[ti],dtype=np.float64);Xval=np.array(X[vi],dtype=np.float64)
    regions=np.array([r['region'] for r in split]);dest=ROOT/'results/baselines_v1';dest.mkdir(parents=True,exist_ok=True)
    report={'run_utc':datetime.now(timezone.utc).isoformat(),'split_id':'split_v1','split_csv_sha256':sha(splitpath),'pilot_manifest_sha256':record['source_manifest_sha256'],'embedding_sha256':sha(features),'configuration':MODEL_CONFIG,'projection':PROJECTION,'regression_units':'kilometers east/north in fixed AEQD projection; inverse-transformed for metrics','evaluation':'spherical haversine, Earth radius 6371.0088 km; same 2,000 validation images for every model','tuning':'none; fixed hyperparameters declared before evaluation','counts':{'train':len(ti),'validation':len(vi)},'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'pyproj':pyproj.__version__},'timing':'wall time with BLAS threads limited to 6; fit excludes feature loading/projection; prediction includes inverse projection for regressors; no embedding extraction or metrics time','models':{},'regional_metrics':{}}
    saved_models={};predictions={};errors_by_model={};nn_ids=['']*len(vi);nn_dist=np.full(len(vi),np.nan)
    with threadpool_limits(limits=6):
        for name in MODEL_CONFIG:
            t=time.perf_counter()
            if name=='constant_mean':model=ytrain.mean(axis=0)
            elif name=='nearest_neighbor':model=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute',n_jobs=1).fit(Xtrain)
            else:model=make_pipeline(StandardScaler(),Ridge(alpha=1.0,fit_intercept=True,solver='cholesky')).fit(Xtrain,ytrain)
            fit_seconds=time.perf_counter()-t;t=time.perf_counter()
            if name=='constant_mean':pred=unproject(np.tile(model,(len(vi),1)))
            elif name=='nearest_neighbor':
                distances,neighbors=model.kneighbors(Xval);match=ti[neighbors[:,0]];pred=xy_latlon[match].copy()
                nn_ids=[split[i]['id'] for i in match];nn_dist=distances[:,0]
                assert np.all(roles[match]=='train')
            else:pred=unproject(model.predict(Xval))
            predict_seconds=time.perf_counter()-t
            assert pred.shape==(2000,2) and np.isfinite(pred).all()
            assert np.all(np.abs(pred[:,0])<=90) and np.all(np.abs(pred[:,1])<=180)
            errors=geographic_errors(xy_latlon[vi],pred)
            predictions[name]=pred;errors_by_model[name]=errors;saved_models[name]=model
            report['models'][name]=metrics(errors)|{'fit_seconds':fit_seconds,'predict_2000_seconds':predict_seconds}
            report['regional_metrics'][name]={region:metrics(errors[regions[vi]==region]) for region in sorted(set(regions[vi]))}
            print(name,json.dumps(report['models'][name]),flush=True)
    with (dest/'validation_predictions.csv').open('w',newline='') as f:
        fields=['model','pilot_row','id','region','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','nearest_training_id','cosine_distance']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name,pred in predictions.items():
            for k,i in enumerate(vi):writer.writerow({'model':name,'pilot_row':int(i),'id':split[i]['id'],'region':regions[i],'true_latitude':xy_latlon[i,0],'true_longitude':xy_latlon[i,1],'pred_latitude':pred[k,0],'pred_longitude':pred[k,1],'error_km':errors_by_model[name][k],'nearest_training_id':nn_ids[k] if name=='nearest_neighbor' else '','cosine_distance':nn_dist[k] if name=='nearest_neighbor' else ''})
    modeldir=ROOT/'data/models';modeldir.mkdir(parents=True,exist_ok=True)
    joblib.dump({'models':saved_models,'training_pilot_rows':ti,'projection':PROJECTION,'configuration':MODEL_CONFIG,'split_csv_sha256':sha(splitpath)},modeldir/'baselines_v1.joblib')
    report['predictions_sha256']=sha(dest/'validation_predictions.csv')
    (dest/'metrics.json').write_text(json.dumps(report,indent=2))
    # Geography-only lower bound for this reference set, not an available image predictor.
    oracle=np.array([float(split[i]['nearest_retained_train_km']) for i in vi]);report['reference_geometry_diagnostic']={'description':'nearest retained training photo by TRUE GPS; diagnostic only, never a predictor','median_distance_km':float(np.median(oracle))}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    labels={'constant_mean':'Constant training mean','nearest_neighbor':'1-NN · cosine ResNet18','ridge':'Ridge · standardized ResNet18'}
    fig,axes=plt.subplots(1,3,figsize=(15,5.7),sharex=True,sharey=True,layout='constrained')
    for ax,name in zip(axes,MODEL_CONFIG):
        scatter=ax.scatter(xy_latlon[vi,1],xy_latlon[vi,0],c=errors_by_model[name],s=9,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True)
        m=report['models'][name];ax.set_title(f"{labels[name]}\nmedian {m['median_km']:.1f} km · mean {m['mean_km']:.1f} km");ax.set_xlabel('True longitude');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.12)
    axes[0].set_ylabel('True latitude');fig.colorbar(scatter,ax=axes,label='Prediction error (km; log color scale)',shrink=.8);fig.suptitle('Validation error by true photo location · frozen split v1',fontsize=16);fig.savefig(dest/'error_maps.png',dpi=180)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for name,e in errors_by_model.items():
        sorted_e=np.sort(e);ax.plot(sorted_e,np.arange(1,len(e)+1)/len(e),label=labels[name])
    ax.set(xlabel='Geographic error (km)',ylabel='Fraction of validation photos',title='Validation error distribution',xlim=(0,1200),ylim=(0,1));ax.grid(alpha=.2);ax.legend();fig.savefig(dest/'error_cdf.png',dpi=180)
    # Deterministic near-median and extreme retrieval examples, not cherry-picked successes.
    order=np.argsort(errors_by_model['nearest_neighbor']);positions=[0,len(order)//2,len(order)-1];fig,axes=plt.subplots(3,2,figsize=(10,10),layout='constrained')
    from PIL import Image
    examples=[]
    for row,pos in enumerate(positions):
        k=int(order[pos]);query=split[vi[k]]['id'];neighbor=nn_ids[k]
        for ax,ident,title in [(axes[row,0],query,f"Validation · {regions[vi[k]]}"),(axes[row,1],neighbor,f"Retrieved train · error {errors_by_model['nearest_neighbor'][k]:.1f} km")]:
            with Image.open(ROOT/'data/images/train'/(ident+'.jpg')) as im:ax.imshow(im.convert('RGB'))
            ax.set_title(title);ax.axis('off')
        examples.append({'rank':int(pos),'validation_id':query,'retrieved_training_id':neighbor,'error_km':float(errors_by_model['nearest_neighbor'][k])})
    fig.suptitle('Retrieval examples: smallest, median-ranked and largest error',fontsize=14);fig.savefig(dest/'retrieval_examples.png',dpi=150)
    report['retrieval_examples']=examples
    (dest/'metrics.json').write_text(json.dumps(report,indent=2));print('Saved predictions, models, metrics and plots to',dest)
if __name__=='__main__':main()
