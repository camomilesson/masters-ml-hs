"""Create/check the game's private reference-image bucket; never display keys."""
import io,json,secrets
from pathlib import Path
import httpx
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
env={}
for line in (ROOT/'game/.env.production.local').read_text().splitlines():
    if line.strip() and not line.lstrip().startswith('#'):
        k,sep,v=line.partition('=')
        if sep:env[k.strip()]=v.strip().strip('"').strip("'")
base=env['SUPABASE_URL'].rstrip('/')+'/storage/v1';key=env['SUPABASE_SECRET_KEY'];bucket='geo-references'
with httpx.Client(headers={'apikey':key,'Authorization':'Bearer '+key},timeout=30) as c:
    r=c.get(base+'/bucket/'+bucket)
    if r.status_code in (400,404):
        r=c.post(base+'/bucket',json={'id':bucket,'name':bucket,'public':False,'file_size_limit':400000,'allowed_mime_types':['image/jpeg']});r.raise_for_status()
        r=c.get(base+'/bucket/'+bucket)
    r.raise_for_status();assert r.json()['public'] is False
    probe='probe/'+secrets.token_hex(16)+'.jpg';b=io.BytesIO();Image.new('RGB',(16,16),(40,80,60)).save(b,format='JPEG');raw=b.getvalue()
    try:
        r=c.post(base+'/object/'+bucket+'/'+probe,content=raw,headers={'Content-Type':'image/jpeg'});r.raise_for_status()
        r=c.get(base+'/object/authenticated/'+bucket+'/'+probe);r.raise_for_status();assert r.content==raw
        public=httpx.get(base+'/object/public/'+bucket+'/'+probe,timeout=20);assert public.status_code!=200
    finally:
        r=c.request('DELETE',base+'/object/'+bucket,json={'prefixes':[probe]});r.raise_for_status()
report={'passed':True,'bucket':bucket,'private':True,'upload_and_authenticated_download':True,'public_download_denied':True,'temporary_probe_removed':True}
(ROOT/'results/game_v1/reference_storage_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
