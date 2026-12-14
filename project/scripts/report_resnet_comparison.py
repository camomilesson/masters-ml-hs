"""Verify checkpoints/predictions and report actual-image benchmark plus paired training."""
import os,json,csv
import numpy as np,torch
from PIL import Image
from torchvision.models import ResNet18_Weights
from sklearn.metrics.pairwise import haversine_distances
from experiment_utils import ROOT,load_data,sha,geographic_errors
from resnet_comparison_common import DEST,CONFIG,GeoResNet,scaling
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
def main():
 data=load_data();r=json.loads((DEST/'metrics.json').read_text());bench=json.loads((DEST/'training_benchmark.json').read_text());cache=json.loads((DEST/'prefix_cache_summary.json').read_text());xm,xs,_,_=scaling(data)
 assert r['provenance']==data['provenance']==bench['provenance']==cache['provenance']
 warm=torch.load(ROOT/'data/models/resnet_comparison_v1_warmup.pt',map_location='cpu',weights_only=True)
 assert sha(ROOT/'data/models/resnet_comparison_v1_warmup.pt')==r['common_checkpoint_sha256']
 device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(6)
 rawidx=np.concatenate([data['ti'][:4],data['vi'][:4]]);transform=ResNet18_Weights.IMAGENET1K_V1.transforms();images=[]
 for i in rawidx:
  with Image.open(ROOT/'data/images/train'/(data['split'][i]['id']+'.jpg')) as im:images.append(transform(im.convert('RGB')))
 raw=torch.stack(images).to(device);modelerrors={};predictor_drift={};all_predictions={}
 for mode in ('frozen','partial'):
  arm=r['arms'][mode];path=DEST/mode/'predictions.csv';assert sha(path)==arm['predictions_sha256']
  with path.open(newline='') as f:rows=list(csv.DictReader(f))
  assert len(rows)==8396
  for role,indices in [('train',data['ti']),('validation',data['vi'])]:
   selected=[row for row in rows if row['split']==role];assert [row['id'] for row in selected]==[data['split'][i]['id'] for i in indices]
   e=np.array([float(row['error_km']) for row in selected]);m=arm['selected'][role]
   assert np.isclose(np.median(e),m['median_km']) and np.isclose(np.mean(e),m['mean_km'])
   for d in (25,50,100):assert np.isclose(np.mean(e<=d),m[f'within_{d}_km'])
   if role=='validation':modelerrors[mode]=e
  best=min(arm['history'],key=lambda x:x['validation']['median_km']);assert arm['selected_epoch']==best['epoch']
  assert all(0<item['train_seconds']<120 for item in arm['history'] if item['epoch']>0),'Invalid per-epoch timings'
  cp=torch.load(ROOT/f'data/models/resnet_comparison_v1_{mode}.pt',map_location='cpu',weights_only=True);assert cp['provenance']==data['provenance']
  changed=[key for key in cp['state_dict'] if not torch.equal(cp['state_dict'][key],warm['state_dict'][key])]
  assert changed==arm['changed_at_selected_checkpoint']
  assert set(changed)<=set(arm['trainable_parameter_names']) and arm['all_frozen_parameters_and_bn_buffers_unchanged']
  assert all(key.startswith('head.') or (mode=='partial' and key.startswith('backbone.layer4.')) for key in changed)
  assert not any('running_' in key or 'num_batches_tracked' in key for key in changed)
  if mode=='partial' and arm['selected_epoch']>0:assert any(key.startswith('backbone.layer4.') for key in changed)
  model=GeoResNet(xm,xs).to(device);model.load_state_dict(cp['state_dict']);model.eval()
  with torch.inference_mode():xy=model(raw).cpu().numpy().astype('float64')*cp['target_scale_km']+cp['target_mean_km'].numpy()
  predicted=data['unproject'](xy);byrow={int(row['pilot_row']):row for row in rows};saved=np.array([[float(byrow[i]['pred_latitude']),float(byrow[i]['pred_longitude'])] for i in rawidx]);drift=geographic_errors(saved,predicted)
  assert float(drift.max())<0.1,'Full image predictions do not match cache-based checkpoint output to 100 m'
  predictor_drift[mode]=float(drift.max())
  independent=np.diag(haversine_distances(np.radians(data['ll'][rawidx]),np.radians(saved)))*6371.0088
  assert np.allclose(independent,[float(byrow[i]['error_km']) for i in rawidx],atol=1e-8,rtol=1e-8)
  all_predictions[mode]=rows;del model
  if device=='mps':torch.mps.empty_cache()
 assert abs(r['arms']['frozen']['initial']['validation']['median_km']-r['arms']['partial']['initial']['validation']['median_km'])<0.01
 checks={'passed':True,'checks':['frozen split/embedding provenance unchanged','same common warmup weights and initial predictions for both arms','same validation IDs, no excluded images in fitting/predictions','scores and threshold accuracies recompute from saved predictions','checkpoint selection matches lowest validation median in history','only declared trainable weights changed; all BN buffers and frozen prefix unchanged','partial selected checkpoint changes layer4 when selected_epoch>0','raw-image checkpoint inference agrees with cache-based predictions on 8 train/validation examples','independent sklearn haversine error spot checks','per-epoch timer values plausible after corrected execution'],'raw_image_vs_saved_max_drift_km':predictor_drift,'verification_device':device}
 (DEST/'verification.json').write_text(json.dumps(checks,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import LogNorm
 fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True,layout='constrained')
 for ax,mode,title in zip(axes,('frozen','partial'),('Frozen backbone + linear head','Layer4 convolutions + same linear head')):
  arm=r['arms'][mode];h=arm['history']
  for role,label in [('train','Train'),('validation','Validation')]:ax.plot([x['epoch'] for x in h],[x[role]['median_km'] for x in h],marker='o',ms=3,label=label)
  ax.axvline(arm['selected_epoch'],c='gray',linestyle='--',label='Selected checkpoint');ax.set(xlabel='Comparison epoch (0 = common warmup endpoint)',title=title);ax.grid(alpha=.2);ax.legend()
 axes[0].set_ylabel('Median geographic error (km)');fig.suptitle('ResNet18: frozen vs partially fine-tuned · unchanged split v1',fontsize=15);fig.savefig(DEST/'learning_curves.png',dpi=180)
 fig,axes=plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True,layout='constrained');truth=data['ll'][data['vi']]
 for ax,mode,title in zip(axes,('frozen','partial'),('Frozen backbone','Partially fine-tuned layer4')):
  e=modelerrors[mode];sc=ax.scatter(truth[:,1],truth[:,0],c=e,s=9,cmap='magma',norm=LogNorm(vmin=1,vmax=1200),linewidths=0,rasterized=True)
  ax.set(xlabel='True longitude',title=f'{title}\nmedian {np.median(e):.1f} km');ax.set_aspect(1/np.cos(np.radians(40)));ax.grid(alpha=.1)
 axes[0].set_ylabel('True latitude');fig.colorbar(sc,ax=axes,label='Geographic error (km; log color scale)',shrink=.8);fig.suptitle('Validation error by true photo location',fontsize=15);fig.savefig(DEST/'error_maps.png',dpi=180)
 text='''# Frozen versus partially fine-tuned ResNet18

Measured 11 December 2026 on the M4 Pro / 24 GB unified-memory Mac. Use unchanged split v1: 6,396 retained training, 2,000 validation, 1,604 excluded. Official test data is never loaded.

## Controlled design

Both arms use ImageNet ResNet18, the same fixed train-only embedding standardization and Linear(512,2) coordinate head, the same AEQD target representation/scale, deterministic official image preprocessing, MSE, batch size, shuffle order and stopping rule. No augmentation. All batch-normalization statistics AND affine parameters remain frozen.

A fixed five-epoch common head warmup (AdamW lr=0.001) initializes both arms with identical weights. AdamW states reset at the fork. Then train the head at lr=0.0001; the partial arm also trains layer4 convolutions at lr=0.00001. Weight decay=0.0001. Maximum 20 comparison epochs; patience=5; select the minimum validation median error, allowing the warmup endpoint as epoch 0. One seed (20261211), one run per arm; no further hyperparameter sweep.

Although layer4 is the final stage, it contains most of ResNet18's weights: about 8.39 million trainable parameters in the partial arm versus 1,026 in the frozen arm. It remains a high-capacity experiment.

## Full-image training-speed benchmark

Actual JPEG decode/preprocessing → encoder → head → backward → AdamW update on MPS. Two warmup steps excluded; zero loader subprocesses. Benchmark weights are discarded before the comparison. Short runs have timing noise and exclude validation, model loading and caching.

| Mode | Batch | Measured images | Seconds | Images/sec | Projected training pass (6,396 images) |
|---|---:|---:|---:|---:|---:|
'''
 for x in bench['results']:text+=f"| {x['mode']} | {x['batch_size']} | {x['measured_images']} | {x['seconds']:.3f} | {x['images_per_second']:.1f} | {x['projected_train_pass_seconds']:.1f} sec |\n"
 text+=f"\nBatch **{bench['selected_batch_size']}** was selected using partial-training throughput, before looking at comparison scores.\n"
 text+='''
## Exact frozen-prefix caching and actual run times

No image augmentation or prefix/batch-normalization updates occur, so outputs through layer3 can be reused exactly. Cache float32 activations for the 8,396 eligible train/validation images. The frozen control equivalently uses the existing pooled embeddings. The partial arm runs trainable layer4 on cached prefix activations; gradients still update layer4 convolutions and the head. This avoids repeatedly decoding and executing the fixed prefix. It is not a full-image training-speed measurement.
'''
 text+=f"\nThe prefix cache occupies {cache['array_bytes']/1e9:.3f} GB and took {cache['seconds']:.2f} seconds including decode, preprocessing, prefix execution, pooled-feature equivalence checks, CPU copy and array flush (model loading and final checksum excluded). Pooled features agree with the original embedding cache to maximum absolute difference **{cache['maximum_pooled_feature_abs_difference_from_original_cache']}**. Common head warmup took {r['common_warmup_seconds']:.2f} seconds, excluding loading/setup.\n\n"
 text+='| Arm | Epochs after warmup | Selected epoch | Cached optimization sec | Per-epoch evaluation sec | Arm wall sec |\n|---|---:|---:|---:|---:|---:|\n'
 for mode,a in r['arms'].items():text+=f"| {mode} | {a['epochs_completed']} | {a['selected_epoch']} | {a['optimization_seconds']:.2f} | {a['per_epoch_evaluation_seconds']:.2f} | {a['arm_wall_seconds']:.2f} |\n"
 text+='''
Arm wall time includes its comparison loop, checkpoint copying and progress writes; final prediction export/model serialization are outside it. Times are not matched compute budgets. Cached optimization speeds must not be interpreted as image-to-model throughput.

## Selected-checkpoint results

| Arm | Train median km | Validation median km | Validation mean km | Within 25 km | Within 50 km | Within 100 km |
|---|---:|---:|---:|---:|---:|---:|
'''
 for mode,a in r['arms'].items():
  t=a['selected']['train'];v=a['selected']['validation'];text+=f"| {mode} | {t['median_km']:.1f} | {v['median_km']:.1f} | {v['mean_km']:.1f} | {v['within_25_km']:.2%} | {v['within_50_km']:.2%} | {v['within_100_km']:.2%} |\n"
 frozen=r['arms']['frozen']['selected']['validation'];partial=r['arms']['partial']['selected']['validation'];gain=(frozen['median_km']-partial['median_km'])/frozen['median_km']*100
 text+=f"\nPartial fine-tuning changes validation median error by **{gain:.1f}% lower** relative to the paired frozen control. The earlier cached-feature MLP reached 251.1 km validation median; compare it as context, not a head-matched ablation.\n"
 text+='''
![Learning curves](learning_curves.png)

![Validation error maps](error_maps.png)

These are validation-selected development results, with no multiple-seed confidence estimates or official-test evaluation. A single paired run cannot establish a universally best architecture or training schedule. The metric-coordinate squared-error objective can still average ambiguous locations; fine-tuning does not remove that limitation.

## Integrity and artifacts

- `config.json`: predeclared comparison policy; `training_benchmark.json`: actual-image speed measurements.
- `prefix_cache_summary.json`: cache timing, shape, checksum and feature equivalence.
- `metrics.json`: common warmup, all epochs, selection, parameters, timings and provenance.
- `frozen/predictions.csv`, `partial/predictions.csv`: aligned training/validation predictions and errors.
- `verification.json`: split isolation, metric checks, parameter/BN invariants and raw-image checkpoint verification.
- `../../data/models/resnet_comparison_v1_{warmup,frozen,partial}.pt`: common start and selected full-image-capable models.
- `../../data/activations/resnet18_layer3_split_v1.npy`: reusable frozen-prefix cache and adjacent row/provenance metadata.

The initial execution was stopped after a per-epoch timer-variable error was found. The separate benchmark/cache were unaffected. That preliminary execution is archived under `instrumentation_attempt1/` and is not included in selected results; the corrected run uses unchanged declared settings.

## Reproduction

```sh
project/.venv/bin/python project/scripts/benchmark_resnet_training.py
project/.venv/bin/python project/scripts/cache_resnet_prefix.py
project/.venv/bin/python project/scripts/train_resnet_comparison.py
project/.venv/bin/python project/scripts/report_resnet_comparison.py
```

The training script refuses to overwrite completed comparison metrics. Use a new version for follow-ups. The report script reads saved results and performs a small raw-image inference check; notebook Run All only displays existing artifacts.

Sources: [PyTorch transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), [BatchNorm2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html), [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html).
'''
 (DEST/'README.md').write_text(text);print(json.dumps(checks,indent=2));print('Saved comparison report, learning curves and error maps.')
if __name__=='__main__':main()
