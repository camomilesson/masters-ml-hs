"""Cache exact float32 outputs of the deterministic, frozen prefix through layer3."""
import json,time,os
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from resnet_comparison_common import ROOT,DEST,seed_everything,scaling,GeoResNet,Images,sync,initialize_config
from experiment_utils import load_data,sha

def main():
 initialize_config();benchmark=json.loads((DEST/'training_benchmark.json').read_text());data=load_data();xm,xs,_,_=scaling(data);device=benchmark['device'];batch=benchmark['selected_batch_size']
 dest=ROOT/'data/activations';dest.mkdir(parents=True,exist_ok=True);path=dest/'resnet18_layer3_split_v1.npy';meta=dest/'resnet18_layer3_split_v1.json'
 indices=np.concatenate([data['ti'],data['vi']]);ids=[data['split'][i]['id'] for i in indices]
 if meta.exists():
  old=json.loads(meta.read_text());assert old['provenance']==data['provenance'] and old['ids']==ids
  assert sha(path)==old['array_sha256'];print('Verified existing frozen prefix cache.');return
 seed_everything();model=GeoResNet(xm,xs).to(device).eval()
 for p in model.parameters():p.requires_grad_(False)
 temp=path.with_suffix('.partial.npy');array=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(len(indices),256,14,14))
 loader=DataLoader(Images(data,indices),batch_size=batch,shuffle=False,num_workers=0)
 features=np.load(ROOT/'data/embeddings/pilot_resnet18_imagenet1k_v1.npy',mmap_mode='r');maxdiff=0.;offset=0;sync(device);start=time.perf_counter()
 with torch.inference_mode():
  for images in loader:
   activation=model.prefix(images.to(device));pooled=model.pooled(activation).cpu().numpy();n=len(images)
   maxdiff=max(maxdiff,float(np.max(np.abs(pooled-features[indices[offset:offset+n]]))))
   array[offset:offset+n]=activation.cpu().numpy();offset+=n
   if offset%1024==0 or offset==len(indices):print('Cached prefix',offset,'/',len(indices),flush=True)
 sync(device);array.flush();elapsed=time.perf_counter()-start;assert offset==8396 and maxdiff<0.001
 del array;temp.replace(path)
 record={'provenance':data['provenance'],'ids':ids,'shape':[len(indices),256,14,14],'dtype':'float32','array_bytes':len(indices)*256*14*14*4,'array_sha256':sha(path),'seconds':elapsed,'images_per_second':len(indices)/elapsed,'maximum_pooled_feature_abs_difference_from_original_cache':maxdiff,'batch_size':batch,'device':device,'method':'cache frozen prefix through layer3; evaluate fixed layer4 to check agreement with original embeddings; no augmentation, all BN fixed; float32 without quantization','timing':'decode/preprocess, prefix, pooled-equivalence check, CPU copy and array flush; excludes model load and final checksum'}
 meta.write_text(json.dumps(record,indent=2));(DEST/'prefix_cache_summary.json').write_text(json.dumps({k:v for k,v in record.items() if k!='ids'},indent=2))
 print('Prefix cache complete:',elapsed,'seconds; pooled max abs difference',maxdiff,flush=True)
if __name__=='__main__':main()
