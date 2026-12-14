"""Controlled frozen-versus-layer4 fine-tuning, using exact frozen-prefix caching."""
import json,time,copy
from datetime import datetime,timezone
import numpy as np,torch
from torch import nn
from experiment_utils import ROOT,load_data,summarize,write_predictions,sha
from resnet_comparison_common import CONFIG,DEST,seed_everything,scaling,GeoResNet,configure,train_mode,optimizer_for,sync,initialize_config

def main():
 initialize_config()
 if (DEST/'metrics.json').exists():raise FileExistsError('Preserve completed comparison; use a new version for a new run.')
 data=load_data();benchmark=json.loads((DEST/'training_benchmark.json').read_text());batch=benchmark['selected_batch_size'];device=benchmark['device']
 cachepath=ROOT/'data/activations/resnet18_layer3_split_v1.npy';cachemeta=json.loads(cachepath.with_suffix('.json').read_text())
 indices=np.concatenate([data['ti'],data['vi']]);assert cachemeta['provenance']==data['provenance']
 assert cachemeta['ids']==[data['split'][i]['id'] for i in indices] and sha(cachepath)==cachemeta['array_sha256']
 cache=np.load(cachepath,mmap_mode='r');assert cache.shape==(8396,256,14,14)
 xm,xs,center,scale=scaling(data);seed_everything()
 xt=torch.tensor(data['Xtrain'],dtype=torch.float32,device=device);xv=torch.tensor(data['Xval'],dtype=torch.float32,device=device);yt=torch.tensor((data['ytrain']-center)/scale,dtype=torch.float32,device=device)
 nt=len(data['ti']);nv=len(data['vi'])
 def prefix_batch(rows):return torch.from_numpy(np.array(cache[rows],copy=True)).to(device)
 def predict(model,mode):
  model.eval();out=[]
  with torch.inference_mode():
   if mode=='frozen':
    a=model.from_features(xt).cpu().numpy();b=model.from_features(xv).cpu().numpy()
   else:
    for start in range(0,len(indices),batch):out.append(model.from_prefix(prefix_batch(slice(start,min(start+batch,len(indices))))).cpu().numpy())
    allout=np.concatenate(out);a,b=allout[:nt],allout[nt:]
  return data['unproject'](a.astype('float64')*scale+center),data['unproject'](b.astype('float64')*scale+center)
 def train_pass(model,mode,optimizer,seed):
  train_mode(model);order=np.random.default_rng(seed).permutation(nt);objective=0.;sync(device);pass_started=time.perf_counter()
  for start in range(0,nt,batch):
   rows=order[start:start+batch];ix=torch.as_tensor(rows,device=device);optimizer.zero_grad(set_to_none=True)
   output=model.from_features(xt[ix]) if mode=='frozen' else model.from_prefix(prefix_batch(rows))
   loss=nn.functional.mse_loss(output,yt[ix])
   if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
   loss.backward();optimizer.step();objective+=float(loss.detach().cpu())*len(rows)
  sync(device);return objective/nt,time.perf_counter()-pass_started
 def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
 # Fixed five-epoch common head warmup; no warmup epoch selected using validation.
 model=GeoResNet(xm,xs).to(device);configure(model,'frozen');opt=optimizer_for(model,'frozen',CONFIG['warmup_head_lr']);warmup=[];warmstart=time.perf_counter()
 for epoch in range(1,CONFIG['warmup_epochs']+1):
  loss,seconds=train_pass(model,'frozen',opt,CONFIG['seed']+10000+epoch);pt,pv=predict(model,'frozen');scores=summarize(data,pt,pv);warmup.append({'epoch':epoch,'scaled_train_mse':loss,'train_seconds':seconds,**scores})
  print('Common head warmup',epoch,'validation median',round(scores['validation']['median_km'],1),flush=True)
 common=cpu_state(model);warmup_seconds=time.perf_counter()-warmstart;del opt,model
 # The same frozen endpoint initializes both arms. AdamW states reset identically.
 common_path=ROOT/'data/models/resnet_comparison_v1_warmup.pt'
 torch.save({'state_dict':common,'configuration':CONFIG,'provenance':data['provenance'],'target_mean_km':torch.tensor(center),'target_scale_km':scale},common_path)
 report={'run_utc':datetime.now(timezone.utc).isoformat(),'configuration':CONFIG,'provenance':data['provenance'],'device':device,'batch_size':batch,'common_warmup_seconds':warmup_seconds,'common_warmup_history':warmup,'common_checkpoint_sha256':sha(common_path),'prefix_cache_sha256':cachemeta['array_sha256'],'arms':{},'timing':'cached optimization and per-epoch evaluation measured separately; frozen arm uses pooled embeddings, partial arm exact float32 layer3 outputs; full-image benchmark is a separate measurement','caveat':'One seed and one development split; validation selects each checkpoint. Official test data is never loaded.'}
 for mode in ('frozen','partial'):
  seed_everything();model=GeoResNet(xm,xs).to(device);model.load_state_dict(common);configure(model,mode);optimizer=optimizer_for(model,mode,CONFIG['head_lr'])
  trainable=[name for name,p in model.named_parameters() if p.requires_grad];pt,pv=predict(model,mode);initial=summarize(data,pt,pv)
  assert abs(initial['validation']['median_km']-warmup[-1]['validation']['median_km'])<0.01,'Arms must start from the same predictor'
  best=initial;best_epoch=0;best_state=cpu_state(model);bad=0;history=[{'epoch':0,'train_seconds':0.0,'evaluation_seconds':0.0,**initial}];armstart=time.perf_counter()
  for epoch in range(1,CONFIG['max_comparison_epochs']+1):
   objective,seconds=train_pass(model,mode,optimizer,CONFIG['seed']+epoch);t=time.perf_counter();pt,pv=predict(model,mode);scores=summarize(data,pt,pv);evalseconds=time.perf_counter()-t
   row={'epoch':epoch,'scaled_train_mse':objective,'train_seconds':seconds,'evaluation_seconds':evalseconds,**scores};history.append(row)
   if scores['validation']['median_km']<best['validation']['median_km']:
    best=scores;best_epoch=epoch;bad=0;best_state=cpu_state(model)
   else:bad+=1
   print(f"{mode} epoch {epoch}: train {scores['train']['median_km']:.1f} km / validation {scores['validation']['median_km']:.1f} km; train {seconds:.2f}s eval {evalseconds:.2f}s; best {best['validation']['median_km']:.1f} @ {best_epoch}",flush=True)
   (DEST/f'{mode}_progress.json').write_text(json.dumps({'mode':mode,'best_epoch':best_epoch,'history':history},indent=2))
   if bad>=CONFIG['early_stopping_patience']:break
  sync(device);elapsed=time.perf_counter()-armstart;final_state=cpu_state(model)
  changed_during_training=[k for k in common if not torch.equal(common[k],final_state[k])]
  changed_selected=[k for k in common if not torch.equal(common[k],best_state[k])]
  assert set(changed_during_training)<=set(trainable) and set(changed_selected)<=set(trainable),'Frozen weights or BN buffers changed'
  if mode=='partial':assert any(k.startswith('backbone.layer4.') for k in changed_during_training)
  model.load_state_dict(best_state);pt,pv=predict(model,mode);selected=summarize(data,pt,pv)
  assert abs(selected['validation']['median_km']-best['validation']['median_km'])<0.01
  arm_dir=DEST/mode;arm_dir.mkdir(exist_ok=True);checksum=write_predictions(arm_dir,data,pt,pv)
  checkpoint={'state_dict':best_state,'configuration':CONFIG,'provenance':data['provenance'],'mode':mode,'target_mean_km':torch.tensor(center),'target_scale_km':scale,'best_epoch':best_epoch,'batch_size':batch}
  torch.save(checkpoint,ROOT/f'data/models/resnet_comparison_v1_{mode}.pt')
  result={'mode':mode,'initial':initial,'selected':selected,'selected_epoch':best_epoch,'epochs_completed':len(history)-1,'stopped_reason':'patience exhausted' if bad>=CONFIG['early_stopping_patience'] else 'maximum epochs','trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_parameter_names':trainable,'changed_during_training':changed_during_training,'changed_at_selected_checkpoint':changed_selected,'all_frozen_parameters_and_bn_buffers_unchanged':True,'optimization_seconds':sum(r['train_seconds'] for r in history),'per_epoch_evaluation_seconds':sum(r['evaluation_seconds'] for r in history),'arm_wall_seconds':elapsed,'history':history,'predictions_sha256':checksum,'effective_cached_training_images_per_second':nt*(len(history)-1)/sum(r['train_seconds'] for r in history)}
  report['arms'][mode]=result;(DEST/f'{mode}_metrics.json').write_text(json.dumps(result,indent=2))
  print('COMPLETED',mode,'selected epoch',best_epoch,json.dumps(selected),flush=True)
  del model,optimizer
  if device=='mps':torch.mps.empty_cache()
 (DEST/'metrics.json').write_text(json.dumps(report,indent=2));print('Comparison complete.',flush=True)
if __name__=='__main__':main()
