"""Concurrent, resumable, CRC-verified range downloads for the frozen pilot."""
import argparse,concurrent.futures,csv,json,struct,time,zlib,threading,random
from pathlib import Path
from datetime import datetime,timezone
import httpx
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);p.add_argument('--limit',type=int,default=21000);p.add_argument('--tag',default='full');p.add_argument('--result-dir',default='results/data_expansion_v2');a=p.parse_args()
 result_dir=ROOT/a.result_dir
 rows=list(csv.DictReader((result_dir/'download_manifest.csv').open()))[:a.limit]
 dest=ROOT/'data/images/train';dest.mkdir(parents=True,exist_ok=True)
 client=httpx.Client(follow_redirects=True,timeout=60,limits=httpx.Limits(max_connections=a.workers+2,max_keepalive_connections=a.workers+2))
 urls={};locks={r['archive']:threading.Lock() for r in rows}; stats={'wire_bytes':0,'requests':0,'retries':0}; lock=threading.Lock()
 def request(url,start,end):
  response=client.get(url,headers={'Range':f'bytes={start}-{end}'})
  with lock: stats['wire_bytes']+=len(response.content);stats['requests']+=1
  response.raise_for_status()
  if response.status_code!=206: raise RuntimeError('Range not honored')
  if len(response.content)!=end-start+1: raise RuntimeError('Wrong range length')
  return response
 def geturl(archive,refresh=False):
  with locks[archive]:
   if archive not in urls or refresh:
    source='https://huggingface.co/datasets/osv5m/osv5m/resolve/cff33609b56b54d8743b7ee7a416eb8433e9a681/'+archive+'?pilot=20261211'
    response=request(source,0,0);urls[archive]=str(response.url)
   return urls[archive]
 def fetch(row):
  out=dest/(row['id']+'.jpg')
  if out.exists():
   image=out.read_bytes()
   if len(image)==int(row['uncompressed']) and zlib.crc32(image)==int(row['crc']):return ('cached',len(image))
  start=int(row['offset']);size=int(row['compressed']);t=time.perf_counter()
  for attempt in range(6):
   try:
    url=geturl(row['archive'],refresh=attempt>0)
    # Small padding permits one range request in the common case; verify actual local header.
    end=start+30+len(row['name'].encode())+1024+size-1
    data=request(url,start,end).content
    h=struct.unpack_from('<4s5H3L2H',data)
    if h[0]!=b'PK\x03\x04':raise RuntimeError('Invalid member header')
    pos=30+h[9]+h[10]
    if pos+size>len(data):data=request(url,start,start+pos+size-1).content
    compressed=data[pos:pos+size]
    method=int(row['method'])
    if method not in (0,8):raise RuntimeError('Unsupported compression')
    image=zlib.decompress(compressed,-15) if method==8 else compressed
    if len(image)!=int(row['uncompressed']) or zlib.crc32(image)!=int(row['crc']):raise RuntimeError('Checksum failed')
    tmp=out.with_suffix('.partial');tmp.write_bytes(image);tmp.replace(out)
    return ('downloaded',len(image))
   except Exception as e:
    with lock:stats['retries']+=1
    if attempt==5:return ('failed',row['id'],type(e).__name__+': '+str(e).split(' for url')[0][:140])
    time.sleep(min(2**attempt,16)+random.random())
 started=datetime.now(timezone.utc).isoformat();t=time.perf_counter();counts={'downloaded':0,'cached':0,'failed':0};failures=[];jpegbytes=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  for i,result in enumerate(pool.map(fetch,rows),1):
   counts[result[0]]+=1
   if result[0]=='failed':failures.append(result[1:])
   elif result[0]=='downloaded':jpegbytes+=result[1]
   if i%100==0 or i==len(rows):print(f'{i}/{len(rows)} {counts} elapsed={time.perf_counter()-t:.1f}s',flush=True)
 elapsed=time.perf_counter()-t;client.close()
 report={'started_utc':started,'workers':a.workers,'requested':len(rows),'elapsed_seconds':elapsed,'counts':counts,'downloaded_jpeg_bytes':jpegbytes,**stats,'images_per_second':counts['downloaded']/elapsed,'jpeg_MB_per_second':jpegbytes/elapsed/1e6,'failures':failures}
 (result_dir/f'download_{a.tag}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
