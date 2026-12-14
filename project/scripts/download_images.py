"""Download selected ZIP members by HTTP Range; verify size and CRC before saving."""
import argparse,csv,struct,urllib.request,zlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(); p.add_argument('--split',choices=['train','test'],required=True); p.add_argument('--limit',type=int,default=3); args=p.parse_args()
rows=list(csv.DictReader((ROOT/'data'/'metadata'/f'{args.split}_download.csv').open()))
for row in rows[:args.limit]:
 out=ROOT/'data'/'images'/args.split/(row['id']+'.jpg'); out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists() and zlib.crc32(out.read_bytes())==int(row['crc']): continue
 start=int(row['offset'])
 url='https://huggingface.co/datasets/osv5m/osv5m/resolve/main/'+row['archive']
 for attempt in range(4):
  try:
   def fetch(a,b):
    req=urllib.request.Request(url+f'?member={a}_{b}',headers={'Range':f'bytes={a}-{b}'})
    with urllib.request.urlopen(req,timeout=90) as r:
     if r.status!=206: raise RuntimeError('Server did not honor Range')
     return r.read()
   header=fetch(start,start+29)
   h=struct.unpack('<4s5H3L2H',header)
   if h[0]!=b'PK\x03\x04': raise RuntimeError('Invalid member header')
   pos=start+30+h[9]+h[10]; compressed=fetch(pos,pos+int(row['compressed'])-1)
   image=zlib.decompress(compressed,-15) if int(row['method'])==8 else compressed
   if len(image)!=int(row['uncompressed']) or zlib.crc32(image)!=int(row['crc']): raise RuntimeError('Member checksum failed')
   tmp=out.with_suffix('.partial'); tmp.write_bytes(image); tmp.replace(out)
   print(out.name,len(image),'verified',flush=True); break
  except Exception:
   if attempt==3: raise
   time.sleep(2**attempt)
