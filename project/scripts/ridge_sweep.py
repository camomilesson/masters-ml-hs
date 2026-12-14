"""Predeclared ridge alpha sweep on cached features and frozen split_v1."""
import json,time,platform
from datetime import datetime,timezone
import joblib,numpy as np,sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from experiment_utils import ROOT,load_data,summarize,write_predictions,initialize
CONFIG={'alphas':[0.01,0.1,1.0,10.0,100.0,1000.0,10000.0,100000.0],'selection':'lowest validation median geographic error; first (smaller alpha) wins exact ties','feature_scaling':'train-only StandardScaler','target':'fixed WGS84 AEQD east/north kilometers','solver':'cholesky','fit_intercept':True,'threads':6}
def main():
    dest=ROOT/'results/ridge_sweep_v1';initialize(dest,CONFIG);data=load_data();rows=[];best=None;started=time.perf_counter()
    with threadpool_limits(limits=6):
        for alpha in CONFIG['alphas']:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha,fit_intercept=True,solver='cholesky'))
            t=time.perf_counter();model.fit(data['Xtrain'],data['ytrain']);fit=time.perf_counter()-t
            t=time.perf_counter();pt=data['unproject'](model.predict(data['Xtrain']));pv=data['unproject'](model.predict(data['Xval']));predict=time.perf_counter()-t
            result={'alpha':alpha,**summarize(data,pt,pv),'fit_seconds':fit,'predict_train_and_val_seconds':predict};rows.append(result)
            print('alpha',alpha,'train median',round(result['train']['median_km'],2),'validation median',round(result['validation']['median_km'],2),flush=True)
            if best is None or result['validation']['median_km']<best['result']['validation']['median_km']:best={'result':result,'model':model,'pt':pt,'pv':pv}
    elapsed=time.perf_counter()-started
    checksum=write_predictions(dest,data,best['pt'],best['pv'])
    models=ROOT/'data/models';models.mkdir(parents=True,exist_ok=True)
    joblib.dump({'model':best['model'],'projection':data['provenance']['projection'],'provenance':data['provenance'],'selected_alpha':best['result']['alpha']},models/'ridge_sweep_v1.joblib')
    report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},'grid_results':rows,'selected':best['result'],'elapsed_seconds':elapsed,'predictions_sha256':checksum,'caveat':'Selected on this development validation set; score is a validation-tuned estimate, not final test performance.'}
    (dest/'metrics.json').write_text(json.dumps(report,indent=2));print('Selected alpha',best['result']['alpha'],json.dumps(best['result']),flush=True)
if __name__=='__main__':main()
