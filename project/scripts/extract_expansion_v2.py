"""Resume pinned StreetCLIP features for additional training; holdout remains unscored."""
import os,csv,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'));os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,torch
from PIL import Image
from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
from experiment_utils import read_csv,sha
D=ROOT/'results/data_expansion_v2';manifest=D/'additional_training.csv';rows=read_csv(manifest);protocol=json.loads((D/'protocol.json').read_text());assert sha(manifest)==protocol['additional_training_sha256']
path=ROOT/'data/embeddings/expansion_v2_streetclip.npy';partial=path.with_suffix('.partial.npy');progress=D/'extraction_progress.json'
if path.exists():raise FileExistsError('Preserve completed features')
revision=json.loads((ROOT/'results/streetclip_v1/model_provenance.json').read_text())['revision'];device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(6)
model=CLIPVisionModelWithProjection.from_pretrained('geolocal/StreetCLIP',revision=revision,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
processor=CLIPImageProcessor.from_pretrained('geolocal/StreetCLIP',revision=revision,local_files_only=True)
for p in model.parameters():p.requires_grad_(False)
def features(batch):
 images=[]
 for r in batch:
  with Image.open(ROOT/'data/images/train'/f"{r['id']}.jpg") as im:images.append(im.convert('RGB'))
 pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
 with torch.inference_mode():x=model(pixel_values=pixels).image_embeds.cpu().numpy()
 assert x.shape==(len(batch),768) and np.isfinite(x).all();return x
if progress.exists():
 old=json.loads(progress.read_text());assert old['manifest_sha256']==sha(manifest) and old['revision']==revision
 done=old['completed'];previous=old['elapsed_seconds'];array=np.lib.format.open_memmap(partial,mode='r+')
else:done=0;previous=0.;array=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(len(rows),768))
features(rows[:16]);start=time.perf_counter()
for offset in range(done,len(rows),16):
 batch=features(rows[offset:offset+16]);array[offset:offset+len(batch)]=batch;done=offset+len(batch)
 if done%256==0 or done==len(rows):
  array.flush();progress.write_text(json.dumps({'manifest_sha256':sha(manifest),'revision':revision,'completed':done,'elapsed_seconds':previous+time.perf_counter()-start},indent=2));print(f'{done}/{len(rows)} embeddings; {previous+time.perf_counter()-start:.1f}s',flush=True)
array.flush();assert np.isfinite(array).all() and (np.linalg.norm(array,axis=1)>0).all();del array;partial.replace(path)
report={'images':len(rows),'revision':revision,'manifest_sha256':sha(manifest),'embedding_sha256':sha(path),'shape':[len(rows),768],'dtype':'float32','device':device,'batch_size':16,'elapsed_seconds':previous+time.perf_counter()-start,'preprocessing':'same pinned official CLIPImageProcessor as pilot','holdout':'not encoded or scored'}
(D/'extraction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
