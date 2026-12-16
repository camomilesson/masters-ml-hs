"""Outbound-only live model worker for the Dónde classroom game.

Run: project/.venv/bin/python project/scripts/game_worker.py
Secrets are read from environment or the ignored game/.env.local, never argv.
"""
import argparse
import base64
from PIL import Image
import io
import os
import re
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse
import httpx
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from predictor import GeoPredictor

def load_env(path):
    if not path.exists():return
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        key,sep,value=line.partition('=')
        if sep:os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))

def reference_images(matches):
    references=[]
    for match in matches:
        with Image.open(match['image_path']) as original:
            rgb=Image.frombytes('RGB',original.size,original.convert('RGB').tobytes())
        def jpeg(size,quality):
            copy=rgb.copy();copy.thumbnail((size,size),Image.Resampling.LANCZOS);buffer=io.BytesIO();copy.save(buffer,format='JPEG',quality=quality,optimize=True);return base64.b64encode(buffer.getvalue()).decode('ascii')
        references.append({'rank':match['rank'],'referenceId':match['reference_id'],'selected':match['selected'],'latitude':match['latitude'],'longitude':match['longitude'],'cosineSimilarity':match['cosine_similarity'],'rankingScore':match['ranking_score'],'aggregationWeight':match['aggregation_weight'],'thumbnailBase64':jpeg(320,75),'imageBase64':jpeg(960,82)})
    return references

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default=None)
    parser.add_argument('--env-file',type=Path,default=ROOT/'game/.env.local')
    parser.add_argument('--device',default='auto',choices=['auto','mps','cuda','cpu'])
    parser.add_argument('--model',default='full_expansion_v1',choices=['full_expansion_v1','soft_weighting_v1'])
    args=parser.parse_args();load_env(args.env_file)
    url=(args.url or os.environ.get('GAME_URL','http://localhost:3000')).rstrip('/')
    parsed=urlparse(url)
    if parsed.scheme!='https' and not (parsed.scheme=='http' and parsed.hostname in ['localhost','127.0.0.1','::1']):parser.error('Use HTTPS for hosted games, or HTTP on localhost.')
    key=os.environ.get('WORKER_SECRET')
    if not key:parser.error('Set WORKER_SECRET in the environment or the ignored env file.')
    stop=threading.Event();identity=str(uuid.uuid4());ready=threading.Event()
    client=httpx.Client(base_url=url,headers={'Authorization':f'Bearer {key}'},timeout=20)
    def post(action,**payload):
        response=client.post('/api/worker',json={'action':action,'workerId':identity,'ready':ready.is_set(),**payload})
        response.raise_for_status();return response.json()
    def heartbeat():
        while not stop.is_set():
            try:post('heartbeat')
            except httpx.HTTPError:pass
            stop.wait(5)
    def shutdown(*_):stop.set()
    signal.signal(signal.SIGINT,shutdown);signal.signal(signal.SIGTERM,shutdown)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        print(f'Connecting to the active demo. Loading {args.model}…',flush=True)
        predictor=GeoPredictor(args.model,device=args.device);predictor.warmup();ready.set()
        print(f'Model ready on {predictor.device}. Waiting for rounds.',flush=True)
        while not stop.is_set():
            try:
                job=post('poll').get('job')
                if not job:stop.wait(1);continue
                if not re.fullmatch(r'/photos/[a-f0-9]{20}\.(?:png|jpg)',job['imagePath']):raise ValueError('Unexpected photo path')
                image=client.get(job['imagePath']);image.raise_for_status()
                if len(image.content)>10*1024*1024:raise ValueError('Photo exceeds 10 MB')
                print(f"Predicting {job['roundId']} from the round photo…",flush=True)
                result=predictor.predict(io.BytesIO(image.content))
                try:references=reference_images(result['matches'])
                except OSError:
                    references=None;print('Reference previews unavailable; submitting coordinates.',flush=True)
                payload={'sessionId':job['sessionId'],'roundId':job['roundId'],'lease':job['lease'],'prediction':{'latitude':result['latitude'],'longitude':result['longitude']},'model':result['model']+':'+result['model_sha256']}
                if references is not None:payload['references']=references
                for attempt in range(5):
                    try:
                        accepted=post('result',**payload)
                        print(f"Submitted live prediction (model {result['elapsed_seconds']:.2f}s).",flush=True)
                        if accepted.get('referencesAvailable') is False and references:print('Reference previews could not be stored; coordinates are submitted.',flush=True)
                        break
                    except httpx.HTTPStatusError as error:
                        if error.response.status_code==409:print('Round already closed; discarded late prediction.',flush=True);break
                        if error.response.status_code in (401,403):raise
                        if attempt==4:raise
                        stop.wait(2**attempt)
                    except httpx.TransportError:
                        if attempt==4:raise
                        stop.wait(2**attempt)
            except httpx.HTTPStatusError as error:
                status=error.response.status_code
                if status in (401,403):raise RuntimeError('Worker authentication rejected. Check WORKER_SECRET matches the game server.') from None
                print(f'Game connection returned {status}; retrying.',flush=True);stop.wait(3)
            except httpx.TransportError:
                print('Connection interrupted; reconnecting…',flush=True);stop.wait(3)
            except (ValueError,OSError,RuntimeError) as error:
                print(f'Photo prediction failed ({type(error).__name__}).',flush=True)
                if 'job' in locals() and job:
                    try:post('result',sessionId=job['sessionId'],roundId=job['roundId'],lease=job['lease'],error='Prediction unavailable')
                    except httpx.HTTPError:pass
                stop.wait(1)
    finally:
        stop.set();thread.join(timeout=3);client.close();print('Worker stopped.',flush=True)
if __name__=='__main__':main()
