"""Frozen, offline-pinned StreetCLIP extraction for the locked reserved holdout manifest."""
import os,json,csv,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'results/holdout_comparison_v1'
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'));os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,torch
from PIL import Image
from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
from experiment_utils import read_csv,sha

def main():
 protocol=json.loads((DEST/'protocol.json').read_text());source=DEST/'holdout_manifest.csv';assert sha(source)==protocol['holdout_manifest_sha256'];rows=read_csv(source);assert len(rows)==1000
 batch=json.loads((ROOT/'results/streetclip_v1/extraction_benchmark.json').read_text())['selected_batch_size'];encoder=protocol['encoder_configuration'];device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(6)
 path=ROOT/'data/embeddings/holdout_v1_streetclip.npy';partial=path.with_suffix('.partial.npy');progress=ROOT/'data/embeddings/holdout_v1_streetclip_progress.json'
 if path.exists():raise FileExistsError('Preserve completed reserved-holdout features.')
 print('Loading pinned local StreetCLIP; frozen holdout extraction on',device,flush=True)
 model=CLIPVisionModelWithProjection.from_pretrained(encoder['model_id'],revision=encoder['revision'],cache_dir=str(ROOT/'.cache/huggingface/hub'),local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
 processor=CLIPImageProcessor.from_pretrained(encoder['model_id'],revision=encoder['revision'],cache_dir=str(ROOT/'.cache/huggingface/hub'),local_files_only=True)
 for p in model.parameters():p.requires_grad_(False)
 def features(selected):
  images=[]
  for row in selected:
   with Image.open(ROOT/'data/images/train'/(row['id']+'.jpg')) as im:images.append(im.convert('RGB'))
  pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
  with torch.inference_mode():x=model(pixel_values=pixels).image_embeds.cpu().numpy()
  assert x.shape==(len(selected),768) and np.isfinite(x).all() and np.all(np.linalg.norm(x,axis=1)>0)
  return x
 if progress.exists():
  old=json.loads(progress.read_text());assert old['holdout_manifest_sha256']==protocol['holdout_manifest_sha256'] and old['encoder_revision']==encoder['revision'];done=old['completed'];previous=old['elapsed_seconds'];array=np.lib.format.open_memmap(partial,mode='r+')
 else:done=0;previous=0.;array=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(len(rows),768))
 features(rows[:batch])
 if device=='mps':torch.mps.synchronize()
 start=time.perf_counter()
 for offset in range(done,len(rows),batch):
  x=features(rows[offset:offset+batch]);array[offset:offset+len(x)]=x;done=offset+len(x)
  if done%128==0 or done==len(rows):
   array.flush();seconds=previous+time.perf_counter()-start;progress.write_text(json.dumps({'holdout_manifest_sha256':protocol['holdout_manifest_sha256'],'encoder_revision':encoder['revision'],'completed':done,'elapsed_seconds':seconds},indent=2));print(f'{done}/{len(rows)} holdout embeddings; {seconds:.1f} sec',flush=True)
 if device=='mps':torch.mps.synchronize()
 array.flush();seconds=previous+time.perf_counter()-start;assert np.isfinite(array).all();del array;partial.replace(path)
 with (ROOT/'data/embeddings/holdout_v1_streetclip_ids.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['id','latitude','longitude']);w.writerows((r['id'],r['latitude'],r['longitude']) for r in rows)
 result={'protocol_sha256':sha(DEST/'protocol.json'),'holdout_manifest_sha256':protocol['holdout_manifest_sha256'],'encoder_id':encoder['model_id'],'encoder_revision':encoder['revision'],'shape':[len(rows),768],'dtype':'float32','device':device,'batch_size':batch,'elapsed_seconds':seconds,'images_per_second':len(rows)/seconds,'embedding_sha256':sha(path),'cache_bytes':len(rows)*768*4,'timing':'decode/preprocess, frozen inference, CPU copy, incremental writes and MPS synchronization; local model loading and one warmup batch excluded'}
 (DEST/'extraction.json').write_text(json.dumps(result,indent=2));print('Holdout extraction complete:',json.dumps(result),flush=True)
if __name__=='__main__':main()
