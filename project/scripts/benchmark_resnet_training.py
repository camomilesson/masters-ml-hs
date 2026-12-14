"""Benchmark actual image-to-coordinate forward/backward steps before training."""
import json,time,platform
from datetime import datetime,timezone
import numpy as np,torch,torchvision
from torch import nn
from torch.utils.data import DataLoader
from resnet_comparison_common import CONFIG,DEST,seed_everything,scaling,GeoResNet,configure,train_mode,optimizer_for,Images,sync,initialize_config
from experiment_utils import load_data

def main():
 initialize_config();data=load_data();xm,xs,center,scale=scaling(data);device='mps' if torch.backends.mps.is_available() else 'cpu'
 target=((data['ytrain']-center)/scale).astype('float32');results=[]
 for mode in ('frozen','partial'):
  for batch in (32,64):
   seed_everything();model=GeoResNet(xm,xs).to(device);configure(model,mode);train_mode(model);optimizer=optimizer_for(model,mode,CONFIG['head_lr'])
   loader=DataLoader(Images(data,data['ti'][:512],target[:512]),batch_size=batch,shuffle=False,num_workers=0)
   iterator=iter(loader)
   for _ in range(2):
    x,y=next(iterator);optimizer.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(x.to(device)),y.to(device));loss.backward();optimizer.step()
   sync(device);start=time.perf_counter();count=0
   for x,y in iterator:
    optimizer.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(x.to(device)),y.to(device));loss.backward();optimizer.step();count+=len(x)
   sync(device);elapsed=time.perf_counter()-start
   assert count>0 and torch.isfinite(loss)
   result={'mode':mode,'batch_size':batch,'warmup_steps':2,'measured_images':count,'seconds':elapsed,'images_per_second':count/elapsed,'projected_train_pass_seconds':6396/(count/elapsed),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'loss_finite':True}
   if device=='mps':result['mps_driver_allocated_bytes']=torch.mps.driver_allocated_memory()
   results.append(result);print(json.dumps(result),flush=True)
   del model,optimizer
   if device=='mps':torch.mps.empty_cache()
 chosen=max([r for r in results if r['mode']=='partial'],key=lambda r:r['images_per_second'])['batch_size']
 report={'measured_utc':datetime.now(timezone.utc).isoformat(),'device':device,'versions':{'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__)},'provenance':data['provenance'],'timing':'JPEG decoding, official preprocessing, loading, forward, MSE backward, AdamW update and MPS synchronization; excludes model load, two warmup steps and validation; zero loader subprocesses','results':results,'selected_batch_size':chosen,'weights_discarded':True,'note':'Benchmarked weights are discarded; actual arms start from the same separately warmed-up head. Epoch projections are estimates and exclude validation and setup.'}
 (DEST/'training_benchmark.json').write_text(json.dumps(report,indent=2));print('Chosen batch size:',chosen,flush=True)
if __name__=='__main__':main()
