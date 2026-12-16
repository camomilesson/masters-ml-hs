"""Check real game storage with a temporary owned row; never print credentials."""
import argparse,json,secrets
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--env-file',type=Path,default=ROOT/'game/.env.production.local');args=p.parse_args()
    env={}
    for line in args.env_file.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            key,sep,value=line.partition('=')
            if sep:env[key.strip()]=value.strip().strip('"').strip("'")
    url=env['SUPABASE_URL'].rstrip('/')+'/rest/v1/geo_games'
    key=env['SUPABASE_SECRET_KEY'];headers={'apikey':key,'Authorization':'Bearer '+key,'Prefer':'return=representation'}
    nonce=secrets.token_hex(16);room=None;report={'passed':False}
    def checked(response):
        if not response.is_success:
            try:code=response.json().get('code','unknown')
            except ValueError:code='unknown'
            raise RuntimeError(f'Supabase returned HTTP {response.status_code}, code {code}. No credentials displayed.')
        return response.json() if response.content else None
    with httpx.Client(headers=headers,timeout=20) as client:
        checked(client.get(url,params={'select':'code,version','limit':'0'}));print('Table is reachable with server credentials.',flush=True)
        try:
            for _ in range(5):
                candidate=''.join(secrets.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(6))
                response=client.post(url,json={'code':candidate,'version':0,'state':{'deployment_probe':nonce}})
                if response.status_code==409:continue
                data=checked(response);room=candidate;assert data[0]['version']==0;break
            if not room:raise RuntimeError('Could not allocate temporary probe row')
            data=checked(client.patch(url,params={'code':'eq.'+room,'version':'eq.0'},json={'version':1,'state':{'deployment_probe':nonce,'updated':True}}));assert len(data)==1 and data[0]['version']==1
            stale=checked(client.patch(url,params={'code':'eq.'+room,'version':'eq.0'},json={'version':2}));assert stale==[]
            rows=checked(client.get(url,params={'code':'eq.'+room,'select':'version,state'}));assert rows==[{'version':1,'state':{'deployment_probe':nonce,'updated':True}}]
            report={'passed':True,'real_supabase_rest':True,'table_read':True,'insert':True,'conditional_update':True,'stale_version_rejected':True,'readback':True}
        finally:
            if room:
                removed=checked(client.delete(url,params={'code':'eq.'+room,'state->>deployment_probe':'eq.'+nonce}));assert len(removed)==1
                report['temporary_row_removed']=True
    dest=ROOT/'results/game_v1';dest.mkdir(exist_ok=True)
    (dest/'supabase_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
