"""Export a geographically spread 30-photo development gallery; strip metadata, preserve RGB pixels.

This gallery is a game, not a new benchmark. It never uses held-out test cohorts.
"""
import csv,hashlib,json,random
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
GAME=ROOT/'game'
with (ROOT/'audit/split_v1.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='validation']
rng=random.Random(20261216)
regions=sorted({r['region'] for r in rows})
selected=[row for region in regions for row in rng.sample([r for r in rows if r['region']==region],2)]
old=json.loads((GAME/'gallery.server.json').read_text())
photos=[]
for row in selected:
    key=hashlib.sha256(('donde-gallery-v1:'+row['id']).encode()).hexdigest()[:20]
    path=GAME/'public/photos'/f'{key}.png'
    with Image.open(ROOT/'data/images/train'/f"{row['id']}.jpg") as original:
        image=Image.frombytes('RGB',original.size,original.convert('RGB').tobytes())
        image.save(path,optimize=True)
    photos.append({'key':key,'path':f'/photos/{key}.png','sourceId':row['id'],'region':row['region'],'latitude':float(row['latitude']),'longitude':float(row['longitude'])})
(GAME/'gallery.server.json').write_text(json.dumps(photos,indent=2)+'\n')
used={p['path'] for p in photos}
for previous in old:
    if previous['path'] not in used:(GAME/'public'/previous['path'].lstrip('/')).unlink(missing_ok=True)
print(f'Exported {len(photos)} metadata-free development photos, two per mainland community.')
