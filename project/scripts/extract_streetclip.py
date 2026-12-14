"""Pinned StreetCLIP vision extraction: benchmark first, then cache aligned pilot features."""
import os,argparse,json,csv,time,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,torch,transformers
from PIL import Image
from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
from experiment_utils import read_csv,sha
DEST=ROOT/'results/streetclip_v1'
CONFIG={'model_id':'geolocal/StreetCLIP','revision':json.loads((DEST/'model_provenance.json').read_text())['revision'],'representation':'unnormalized projected image_embeds from CLIPVisionModelWithProjection; cosine retrieval handles L2 normalization internally; ridge uses train-only StandardScaler','dtype':'float32','expected_dimensions':768,'preprocessing':'pinned official CLIPImageProcessor (RGB, bicubic resize336, center crop336, CLIP normalization)','benchmark_batch_sizes':[4,8,16],'benchmark_images':64,'benchmark_warmup_batches':1,'extraction_rows':'all 10000 pilot images in frozen manifest order; no training/fine-tuning','trust_remote_code':False}
def sync(device):
 if device=='mps':torch.mps.synchronize()
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['benchmark','extract'],required=True);a=p.parse_args();DEST.mkdir(exist_ok=True)
 cfg=DEST/'extraction_config.json'
 if cfg.exists():assert json.loads(cfg.read_text())==CONFIG
 else:cfg.write_text(json.dumps(CONFIG,indent=2))
 rows=read_csv(ROOT/'audit/pilot_manifest.csv');assert len(rows)==10000
 torch.set_num_threads(6);device='mps' if torch.backends.mps.is_available() else 'cpu';cache=str(ROOT/'.cache/huggingface/hub')
 print('Loading pinned StreetCLIP vision model on',device,flush=True);loadstart=time.perf_counter()
 # Full checkpoint also contains unused text weights. Vision projection keys load directly.
 model=CLIPVisionModelWithProjection.from_pretrained(CONFIG['model_id'],revision=CONFIG['revision'],cache_dir=cache,trust_remote_code=False,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
 processor=CLIPImageProcessor.from_pretrained(CONFIG['model_id'],revision=CONFIG['revision'],cache_dir=cache)
 for param in model.parameters():param.requires_grad_(False)
 loadseconds=time.perf_counter()-loadstart
 def batch_features(selected):
  images=[]
  for row in selected:
   with Image.open(ROOT/'data/images/train'/(row['id']+'.jpg')) as im:images.append(im.convert('RGB'))
  pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
  with torch.inference_mode():features=model(pixel_values=pixels).image_embeds.cpu().numpy()
  assert features.shape==(len(selected),768) and np.isfinite(features).all() and np.all(np.linalg.norm(features,axis=1)>0)
  return features
 common={'model':CONFIG,'device':device,'parameters':sum(p.numel() for p in model.parameters()),'model_and_processor_load_seconds':loadseconds,'versions':{'python':platform.python_version(),'torch':str(torch.__version__),'transformers':transformers.__version__},'timing':'JPEG decode, pinned official preprocessing, loading, forward pass, CPU feature copy and MPS synchronization; excludes model load and one warmup batch','manifest_sha256':sha(ROOT/'audit/pilot_manifest.csv')}
 if a.mode=='benchmark':
  records=[]
  for batch in CONFIG['benchmark_batch_sizes']:
   batch_features(rows[:batch]);sync(device);start=time.perf_counter()
   outputs=[]
   for offset in range(0,64,batch):outputs.append(batch_features(rows[offset:offset+batch]))
   sync(device);seconds=time.perf_counter()-start
   records.append({'batch_size':batch,'images':64,'seconds':seconds,'images_per_second':64/seconds,'projected_10000_seconds':10000/(64/seconds)})
   print(json.dumps(records[-1]),flush=True)
   if device=='mps':torch.mps.empty_cache()
  # Verify feature consistency across batch configurations on the same images.
  control=batch_features(rows[:4]);comparison=np.concatenate(outputs)[:4];drift=float(np.max(np.abs(control-comparison)));assert np.allclose(control,comparison,rtol=0.005,atol=0.005)
  best=max(records,key=lambda r:r['images_per_second']);common.update(results=records,selected_batch_size=best['batch_size'],batch_consistency_max_abs_difference=drift)
  (DEST/'extraction_benchmark.json').write_text(json.dumps(common,indent=2));print('Selected batch',best['batch_size'],flush=True)
 else:
  report=json.loads((DEST/'extraction_benchmark.json').read_text());batch=report['selected_batch_size'];dest=ROOT/'data/embeddings';path=dest/'pilot_streetclip.npy';partial=dest/'pilot_streetclip.partial.npy';progress=dest/'pilot_streetclip_progress.json'
  if path.exists():raise FileExistsError('Completed StreetCLIP cache exists; preserve it.')
  if progress.exists():
   old=json.loads(progress.read_text());assert old['manifest_sha256']==common['manifest_sha256'] and old['model']==CONFIG
   done=old['completed'];array=np.lib.format.open_memmap(partial,mode='r+');previous=old['elapsed_seconds']
  else:done=0;previous=0.;array=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(10000,768))
  batch_features(rows[:batch]);sync(device);start=time.perf_counter();initial=done
  for offset in range(done,10000,batch):
   features=batch_features(rows[offset:offset+batch]);array[offset:offset+len(features)]=features;done=offset+len(features)
   if done%256==0 or done==10000:
    array.flush();seconds=previous+time.perf_counter()-start
    progress.write_text(json.dumps({'model':CONFIG,'manifest_sha256':common['manifest_sha256'],'completed':done,'elapsed_seconds':seconds},indent=2))
    print(f'{done}/10000 StreetCLIP embeddings; {seconds:.1f} sec cumulative extraction',flush=True)
  sync(device);array.flush();seconds=previous+time.perf_counter()-start
  assert array.shape==(10000,768) and np.isfinite(array).all() and np.all(np.linalg.norm(array,axis=1)>0)
  del array;partial.replace(path)
  with (dest/'pilot_streetclip_ids.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['id','latitude','longitude']);w.writerows((r['id'],r['latitude'],r['longitude']) for r in rows)
  common.update(batch_size=batch,images=10000,shape=[10000,768],cache_bytes=10000*768*4,elapsed_seconds=seconds,images_per_second=10000/seconds,embedding_sha256=sha(path),resumed_from=initial)
  (DEST/'extraction.json').write_text(json.dumps(common,indent=2));print('Extraction complete',json.dumps(common),flush=True)
if __name__=='__main__':main()
