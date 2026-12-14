"""Benchmark and cache deterministic ResNet18 ImageNet embeddings on local images."""
import argparse,csv,json,time,platform,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCH_HOME',str(ROOT/'.cache/torch'))
import numpy as np
import torch,torchvision
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18,ResNet18_Weights

class Images(Dataset):
 def __init__(self,rows):self.rows=rows;self.transform=ResNet18_Weights.IMAGENET1K_V1.transforms()
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  with Image.open(ROOT/'data/images/train'/(self.rows[i]['id']+'.jpg')) as im:return self.transform(im.convert('RGB'))

def sync(device):
 if device=='mps':torch.mps.synchronize()

def run(model,rows,device,batch,workers,save=False):
 loader=DataLoader(Images(rows),batch_size=batch,shuffle=False,num_workers=workers,persistent_workers=False)
 model.to(device).eval()
 # Warm up on synthetic tensors outside measured loader / forward pass.
 with torch.inference_mode():
  x=torch.zeros(batch,3,224,224,device=device)
  for _ in range(3):model(x)
 sync(device);outputs=[];start=time.perf_counter();forward=0
 with torch.inference_mode():
  for images in loader:
   sync(device);t=time.perf_counter()
   emb=model(images.to(device)).cpu().numpy()
   sync(device);forward+=time.perf_counter()-t
   if not np.isfinite(emb).all():raise RuntimeError('Non-finite embeddings')
   if save:outputs.append(emb)
 sync(device);elapsed=time.perf_counter()-start
 report={'device':device,'batch_size':batch,'loader_workers':workers,'images':len(rows),'elapsed_seconds':elapsed,'images_per_second':len(rows)/elapsed,'forward_and_transfer_seconds':forward,'warmup_batches':3,'timing':'JPEG decode, official preprocessing, loading, forward, CPU transfer; model/weights load and warmup excluded'}
 if save:
  t=time.perf_counter();array=np.concatenate(outputs)
  if array.shape!=(len(rows),512):raise RuntimeError('Invalid embedding shape')
  dest=ROOT/'data/embeddings';dest.mkdir(parents=True,exist_ok=True)
  np.save(dest/'pilot_resnet18_imagenet1k_v1.npy',array)
  with (dest/'pilot_ids.csv').open('w') as f:
   w=csv.writer(f);w.writerow(['id','latitude','longitude']);w.writerows((r['id'],r['latitude'],r['longitude']) for r in rows)
  report['cache_write_seconds']=time.perf_counter()-t;report['cache_bytes']=array.nbytes;report['shape']=list(array.shape)
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['calibrate','extract'],default='calibrate');a=p.parse_args()
 torch.set_num_threads(6)
 rows=list(csv.DictReader((ROOT/'audit/pilot_manifest.csv').open()))
 available=[r for r in rows if (ROOT/'data/images/train'/(r['id']+'.jpg')).exists()]
 info={'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'mps_available':torch.backends.mps.is_available(),'mps_built':torch.backends.mps.is_built(),'model':'resnet18','weights':'IMAGENET1K_V1','preprocessing':str(ResNet18_Weights.IMAGENET1K_V1.transforms()),'torch_cpu_threads':torch.get_num_threads()}
 print(json.dumps(info),flush=True)
 t=time.perf_counter();model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1);model.fc=torch.nn.Identity();info['model_load_seconds']=time.perf_counter()-t
 if a.mode=='calibrate':
  subset=available[:512]
  if len(subset)<64:raise RuntimeError('Need at least 64 downloaded images')
  configs=[('cpu',32,0)]
  if info['mps_available']:configs += [('mps',b,w) for b,w in [(16,0),(32,0),(64,0),(32,4),(64,4)]]
  results=[]
  for device,batch,workers in configs:
   r=run(model,subset,device,batch,workers);results.append(r);print(json.dumps(r),flush=True)
  info['results']=results
  (ROOT/'audit/embedding_calibration.json').write_text(json.dumps(info,indent=2))
 else:
  if len(available)!=10000:raise RuntimeError(f'Expected 10k images, found {len(available)}')
  calibration=json.loads((ROOT/'audit/embedding_calibration.json').read_text())
  best=max(calibration['results'],key=lambda x:x['images_per_second'])
  info['result']=run(model,rows,best['device'],best['batch_size'],best['loader_workers'],save=True)
  (ROOT/'audit/embedding_extraction.json').write_text(json.dumps(info,indent=2));print(json.dumps(info['result']),flush=True)
if __name__=='__main__':main()
