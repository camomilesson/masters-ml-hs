"""Read ZIP central directories over HTTP ranges, without downloading archives."""
import urllib.request,json,struct,time,concurrent.futures,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='https://huggingface.co/datasets/osv5m/osv5m/'
def getrange(path,start,end):
 u=BASE+'resolve/main/'+path+f'?audit_range={start}_{end}'
 r=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={start}-{end}'}),timeout=90)
 if r.status!=206: raise RuntimeError(f'Range unsupported: {r.status}')
 b=r.read()
 if len(b)!=end-start+1: raise RuntimeError('Unexpected range length')
 return b
files=[]
for split in ('train','test'):
 files.extend(json.load(urllib.request.urlopen(BASE.replace('/datasets/','/api/datasets/')+'tree/main/images/'+split)))
def inspect(f):
 path=f['path']; size=f['size']; cache=ROOT/'audit'/(path.replace('/','_')+'.json')
 if cache.exists(): return json.loads(cache.read_text())
 tail=getrange(path,size-65536,size-1)
 pos=tail.rfind(b'PK\x05\x06'); e=struct.unpack_from('<4s4H2LH',tail,pos)
 cdsize,offset=e[5:7]
 if offset==0xffffffff: raise RuntimeError('ZIP64 requires additional handling')
 data=getrange(path,offset,offset+cdsize-1); i=0; entries=[]
 while i<len(data):
  h=struct.unpack_from('<4s6H3L5H2L',data,i)
  if h[0]!=b'PK\x01\x02': raise RuntimeError('Bad central directory')
  n,x,c=h[10:13]; name=data[i+46:i+46+n].decode()
  entries.append({'name':name,'compressed':h[8],'uncompressed':h[9],'offset':h[16],'method':h[4],'crc':h[7]})
  i+=46+n+x+c
 result={'path':path,'size':size,'index_bytes':cdsize+65536,'entries':entries}
 cache.write_text(json.dumps(result)); return result
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for result in pool.map(inspect,files):
  print(result['path'],len(result['entries']),'index bytes',result['index_bytes'],flush=True)
