"""One fixed small MLP, early stopped on frozen validation median distance."""
import os,json,time,random,platform,copy
from datetime import datetime,timezone
import numpy as np,torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from experiment_utils import ROOT,load_data,summarize,write_predictions,initialize
CONFIG={'seed':20261211,'architecture':[512,256,64,2],'activation':'ReLU','dropout':0.1,'optimizer':'AdamW','learning_rate':0.001,'weight_decay':0.0001,'batch_size':128,'max_epochs':200,'early_stopping_patience':25,'selection':'lowest validation median geographic error; first epoch wins ties','feature_scaling':'StandardScaler fitted on retained training only','target_scaling':'subtract training coordinate mean, divide both axes by one training RMS coordinate standard deviation; preserves isotropic squared-distance loss','loss':'MSE on scaled metric coordinate outputs','torch_cpu_threads':6,'runs':1}
def architecture():return nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Dropout(0.1),nn.Linear(256,64),nn.ReLU(),nn.Dropout(0.1),nn.Linear(64,2))
def main():
    dest=ROOT/'results/mlp_v1';initialize(dest,CONFIG);data=load_data()
    random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed']);torch.set_num_threads(6)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    scaler=StandardScaler().fit(data['Xtrain']);xt=scaler.transform(data['Xtrain']).astype('float32');xv=scaler.transform(data['Xval']).astype('float32')
    center=data['ytrain'].mean(axis=0);scale=float(np.sqrt(np.mean(np.var(data['ytrain'],axis=0))))
    yt=((data['ytrain']-center)/scale).astype('float32')
    xt=torch.from_numpy(xt).to(device);xv=torch.from_numpy(xv).to(device);yt=torch.from_numpy(yt).to(device)
    model=architecture().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay']);loss_fn=nn.MSELoss()
    generator=torch.Generator().manual_seed(CONFIG['seed']);history=[];best_score=float('inf');best_state=None;best_epoch=None;bad=0;started=time.perf_counter()
    def evaluate():
        model.eval()
        with torch.inference_mode():
            outt=model(xt).cpu().numpy();outv=model(xv).cpu().numpy()
        return data['unproject'](outt.astype('float64')*scale+center),data['unproject'](outv.astype('float64')*scale+center)
    print('Training one MLP on',device,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    for epoch in range(1,CONFIG['max_epochs']+1):
        model.train();order=torch.randperm(len(xt),generator=generator);total=0
        for indices in order.split(CONFIG['batch_size']):
            indices=indices.to(device);optimizer.zero_grad(set_to_none=True);pred=model(xt[indices]);loss=loss_fn(pred,yt[indices])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward();optimizer.step();total+=loss.detach().item()*len(indices)
        pt,pv=evaluate();scores=summarize(data,pt,pv)
        record={'epoch':epoch,'training_objective_scaled_mse_with_dropout':total/len(xt),**scores};history.append(record)
        if scores['validation']['median_km']<best_score:
            best_score=scores['validation']['median_km'];best_epoch=epoch;bad=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:bad+=1
        if epoch==1 or epoch%10==0:print(f"epoch {epoch}: train median {scores['train']['median_km']:.1f} km / val {scores['validation']['median_km']:.1f} km; best {best_score:.1f} @ {best_epoch}",flush=True)
        if bad>=CONFIG['early_stopping_patience']:break
    elapsed=time.perf_counter()-started;model.load_state_dict(best_state);pt,pv=evaluate();selected=summarize(data,pt,pv)
    assert np.isclose(selected['validation']['median_km'],best_score,atol=0.01)
    checksum=write_predictions(dest,data,pt,pv)
    checkpoint={'state_dict':best_state,'configuration':CONFIG,'projection':data['provenance']['projection'],'provenance':data['provenance'],'x_mean':torch.tensor(scaler.mean_),'x_scale':torch.tensor(scaler.scale_),'x_n_samples_seen':int(scaler.n_samples_seen_),'target_mean_km':torch.tensor(center),'target_scale_km':scale,'best_epoch':best_epoch}
    torch.save(checkpoint,ROOT/'data/models/mlp_v1.pt')
    report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'device':device,'versions':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__},'parameters':sum(p.numel() for p in model.parameters()),'epochs_completed':len(history),'best_epoch':best_epoch,'stopped_reason':'patience exhausted' if bad>=CONFIG['early_stopping_patience'] else 'max epochs','training_seconds':elapsed,'selected':selected,'history':history,'predictions_sha256':checksum,'caveats':['One seeded run; accelerator execution is not guaranteed bitwise reproducible.','Epoch selected using the same development validation set; reported score is validation-tuned, not final test performance.','Features are frozen; encoder weights were not trained.']}
    (dest/'metrics.json').write_text(json.dumps(report,indent=2));print('Selected epoch',best_epoch,json.dumps(selected),'training seconds',round(elapsed,2),flush=True)
if __name__=='__main__':main()
