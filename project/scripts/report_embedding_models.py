"""Verify embedding experiments and save comparison figures/report without retraining."""
import os,json,csv,hashlib
from pathlib import Path
import joblib,numpy as np,torch
from pyproj import CRS,Transformer
from sklearn.metrics.pairwise import haversine_distances
from experiment_utils import ROOT,load_data,summarize
from train_embedding_mlp import architecture
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))

def main():
    data=load_data();base=json.loads((ROOT/'results/baselines_v1/metrics.json').read_text());ridge=json.loads((ROOT/'results/ridge_sweep_v1/metrics.json').read_text());mlp=json.loads((ROOT/'results/mlp_v1/metrics.json').read_text())
    dest=ROOT/'results/embedding_comparison_v1';dest.mkdir(parents=True,exist_ok=True)
    models={'ridge':joblib.load(ROOT/'data/models/ridge_sweep_v1.joblib'),'mlp':torch.load(ROOT/'data/models/mlp_v1.pt',map_location='cpu',weights_only=True)}
    for result in (ridge,mlp):assert result['provenance']==data['provenance']
    # Alpha=1 is an exact control against the original baseline.
    control=next(r for r in ridge['grid_results'] if r['alpha']==1)
    assert np.isclose(control['validation']['median_km'],base['models']['ridge']['median_km'],atol=1e-8,rtol=0)
    assert ridge['selected']['alpha']==min(ridge['grid_results'],key=lambda x:x['validation']['median_km'])['alpha']
    assert mlp['best_epoch']==min(mlp['history'],key=lambda x:x['validation']['median_km'])['epoch']
    cp=models['mlp'];assert cp['x_n_samples_seen']==6396
    assert np.allclose(cp['x_mean'].numpy(),data['Xtrain'].mean(axis=0))
    assert np.allclose(cp['target_mean_km'].numpy(),data['ytrain'].mean(axis=0))
    assert np.isclose(cp['target_scale_km'],np.sqrt(np.mean(np.var(data['ytrain'],axis=0))))
    selected_predictions={}
    for name,result,folder in [('ridge',ridge,'ridge_sweep_v1'),('mlp',mlp,'mlp_v1')]:
        path=ROOT/'results'/folder/'predictions.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==result['predictions_sha256']
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==8396
        for role,indices in [('train',data['ti']),('validation',data['vi'])]:
            selected=[r for r in rows if r['split']==role]
            assert [r['id'] for r in selected]==[data['split'][i]['id'] for i in indices]
            errors=np.array([float(r['error_km']) for r in selected]);scores=result['selected'][role]
            assert np.isclose(np.median(errors),scores['median_km']) and np.isclose(errors.mean(),scores['mean_km'])
            for d in (25,50,100):assert np.isclose(np.mean(errors<=d),scores[f'within_{d}_km'])
            predicted=np.array([[float(r['pred_latitude']),float(r['pred_longitude'])] for r in selected]);samples=np.array([0,len(indices)//2,len(indices)-1])
            independent=np.diag(haversine_distances(np.radians(data['ll'][indices[samples]]),np.radians(predicted[samples])))*6371.0088
            assert np.allclose(independent,errors[samples],rtol=1e-8,atol=1e-8)
            if role=='validation':selected_predictions[name]=(predicted,errors)
    assert int(models['ridge']['model'].named_steps['standardscaler'].n_samples_seen_)==6396
    assert np.allclose(models['ridge']['model'].named_steps['standardscaler'].mean_,data['Xtrain'].mean(axis=0))
    sample=data['Xval'][[0,1000,1999]]
    pred=data['unproject'](models['ridge']['model'].predict(sample));assert np.allclose(pred,selected_predictions['ridge'][0][[0,1000,1999]],atol=1e-8,rtol=0)
    torch.set_num_threads(6);model=architecture();model.load_state_dict(cp['state_dict']);model.eval()
    scaled=((sample-cp['x_mean'].numpy())/cp['x_scale'].numpy()).astype('float32')
    with torch.inference_mode():xy=model(torch.from_numpy(scaled)).numpy().astype('float64')*cp['target_scale_km']+cp['target_mean_km'].numpy()
    pred=data['unproject'](xy)
    assert np.allclose(pred,selected_predictions['mlp'][0][[0,1000,1999]],atol=0.001,rtol=0),'CPU checkpoint predictions differ from saved GPU results'
    checks={'passed':True,'checks':['frozen split and embedding hashes match initial baselines','alpha=1 control reproduces original ridge validation median','minimum validation median selects ridge alpha and MLP checkpoint','same train/validation IDs and no excluded rows in prediction files','feature scaler and target center/scale fit retained training only','saved metrics and threshold scores recompute from predictions','independent sklearn haversine spot checks','serialized ridge and CPU MLP checkpoint reproduce saved predictions (MLP tolerance 0.001 degrees across CPU/MPS)']}
    (dest/'verification.json').write_text(json.dumps(checks,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    grid=ridge['grid_results'];ax=axes[0]
    for role,label in [('train','Train'),('validation','Validation')]:ax.plot([r['alpha'] for r in grid],[r[role]['median_km'] for r in grid],marker='o',label=label)
    ax.axvline(ridge['selected']['alpha'],c='gray',linestyle='--',label='Selected alpha');ax.set(xscale='log',xlabel='Ridge alpha',ylabel='Median geographic error (km)',title='Ridge: limited improvement from regularization');ax.legend();ax.grid(alpha=.2)
    h=mlp['history'];ax=axes[1]
    for role,label in [('train','Train (dropout off)'),('validation','Validation')]:ax.plot([r['epoch'] for r in h],[r[role]['median_km'] for r in h],label=label)
    ax.axvline(mlp['best_epoch'],c='gray',linestyle='--',label='Selected epoch');ax.set(xlabel='MLP epoch',ylabel='Median geographic error (km)',title='MLP: training improves much more than validation');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Frozen ResNet18 embeddings · unchanged buffered split v1',fontsize=15);fig.savefig(dest/'diagnostics.png',dpi=180)
    from matplotlib.colors import LogNorm
    with (ROOT/'results/baselines_v1/validation_predictions.csv').open() as f:old=[r for r in csv.DictReader(f) if r['model']=='ridge']
    original_errors=np.array([float(r['error_km']) for r in old]);truth=data['ll'][data['vi']]
    fig,axes=plt.subplots(1,3,figsize=(15,5.5),sharex=True,sharey=True,layout='constrained')
    items=[('Original ridge · alpha 1',original_errors),('Selected ridge · alpha 1,000',selected_predictions['ridge'][1]),('MLP · selected epoch '+str(mlp['best_epoch']),selected_predictions['mlp'][1])]
    for ax,(label,errors) in zip(axes,items):
        scatter=ax.scatter(truth[:,1],truth[:,0],c=errors,s=9,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True);ax.set_title(f'{label}\nmedian {np.median(errors):.1f} km');ax.set_xlabel('True longitude');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.1)
    axes[0].set_ylabel('True latitude');fig.colorbar(scatter,ax=axes,label='Geographic error (km; log color scale)',shrink=.8);fig.suptitle('Validation coordinate errors: linear and nonlinear heads',fontsize=15);fig.savefig(dest/'error_maps.png',dpi=180)
    text='''# Ridge sweep and small embedding MLP

Measured 11 December 2026 on the existing frozen ResNet18 embeddings and unchanged split v1 (6,396 train / 2,000 validation). Excluded images never enter fitting. Official test data is not loaded.

## Predeclared experiments

- Ridge alphas: 0.01, 0.1, 1, 10, 100, 1,000, 10,000, 100,000. Train-only StandardScaler; fixed AEQD coordinate targets. Select the smallest validation median distance error.
- One MLP: 512 → 256 → 64 → 2, ReLU, dropout 0.1 after each hidden activation. AdamW, lr=0.001, weight decay=0.0001, batch=128. Maximum 200 epochs, patience=25. Seed=20261211; one run.
- MLP input scaler and target center/scale use retained training only. Both target axes share a single RMS training coordinate standard deviation, preserving isotropic projected squared error up to a constant factor. Select the checkpoint with lowest validation median geographic error.
- All geographic scores use haversine after inverse projection, just as the original baselines. No clipping/snap-to-road. Validation is used for model selection here; results are tuned development estimates, not final test performance.

## Comparison

| Model | Train median km | Validation median km | Validation mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
'''
    values=[('Original ridge alpha=1',control['train'],control['validation']),('Selected ridge alpha=1000',ridge['selected']['train'],ridge['selected']['validation']),('MLP selected checkpoint',mlp['selected']['train'],mlp['selected']['validation'])]
    for label,t,v in values:text+=f"| {label} | {t['median_km']:.1f} | {v['median_km']:.1f} | {v['mean_km']:.1f} | {v['within_25_km']:.2%} | {v['within_50_km']:.2%} | {v['within_100_km']:.2%} |\n"
    text+=f"\nRidge sweep: {ridge['elapsed_seconds']:.2f} seconds for fitting/evaluating the eight candidates (artifact loading/writes excluded). MLP: {mlp['parameters']:,} parameters, device {mlp['device']}, {mlp['epochs_completed']} epochs, selected epoch {mlp['best_epoch']}, {mlp['training_seconds']:.2f} seconds of training and per-epoch evaluation (setup/loading excluded).\n"
    text+='''
## Interpretation

Regularization improves ridge median validation error only about 1.5% relative to alpha=1, suggesting its initial alpha was not the main limitation. The nonlinear head improves median validation error about 9.5% relative to selected ridge, but has a large train/validation gap: about 45 km versus 251 km. It fits the training set much better than it generalizes. This supports a generalization limitation for this MLP; it does not isolate whether sample size, features, regularization or task ambiguity is the primary cause.

MLP close-localization performance remains weak (1.4% within 25 km), below the original 1-NN reference (15.1%). Different predictors still trade coarse average accuracy against occasional close matches. Do not equate lower median error with success on every metric.

![Regularization and learning curves](diagnostics.png)

![Validation error maps](error_maps.png)

The learning curve shows continuing training gains without comparable validation gains. Scores shown in the table are from the best selected checkpoint, not the last epoch. Only one seeded run and one spatial validation split were used. MPS execution is not guaranteed bitwise reproducible.

## Artifacts

- `../ridge_sweep_v1/config.json`, `metrics.json`: declared grid, every alpha's train/validation scores, selected alpha, timings and provenance.
- `../mlp_v1/config.json`, `metrics.json`: declared architecture/training settings, full epoch history, chosen checkpoint and scores.
- `../ridge_sweep_v1/predictions.csv`, `../mlp_v1/predictions.csv`: aligned train and validation predictions; excluded images absent.
- `../../data/models/ridge_sweep_v1.joblib`, `../../data/models/mlp_v1.pt`: selected fitted models and train-only preprocessing.
- `verification.json`: split/hash alignment, training-only scaler checks, metric recomputation, independent distance checks and saved-model reproduction.

## Reproduction

```sh
project/.venv/bin/python project/scripts/ridge_sweep.py
project/.venv/bin/python project/scripts/train_embedding_mlp.py
project/.venv/bin/python project/scripts/report_embedding_models.py
```

Training scripts refuse to overwrite a completed run directory. Preserve these runs and use a new version for follow-up experiments. The report script reads saved results and regenerates comparison outputs without training. Notebook Run All remains read-only.

Proposed next work: compare stronger regularization or a smaller nonlinear head, and train geography-adapted CNN features using a controlled frozen-versus-fine-tuned comparison. Additional training data needs a validation-safe selection with the same held-out locations and buffer/sequence rules. No further experiment is run by this report.
'''
    (dest/'README.md').write_text(text);print(json.dumps(checks,indent=2));print('Saved comparison report and plots.')
if __name__=='__main__':main()
