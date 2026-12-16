"""Export three deterministic development photos; strip metadata, preserve RGB pixels.

This gallery is a game, not a new benchmark. It never uses held-out test cohorts.
"""
import csv,hashlib,json,random
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
GAME=ROOT/'game'
with (ROOT/'audit/split_v1.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='validation']
selected=random.Random(20261215).sample(rows,3)
photos=[]
for row in selected:
    key=hashlib.sha256(('donde-gallery-v1:'+row['id']).encode()).hexdigest()[:20]
    path=GAME/'public/photos'/f'{key}.png'
    with Image.open(ROOT/'data/images/train'/f"{row['id']}.jpg") as original:
        image=Image.frombytes('RGB',original.size,original.convert('RGB').tobytes())
        image.save(path,optimize=True)
    photos.append({'key':key,'path':f'/photos/{key}.png','sourceId':row['id'],'latitude':float(row['latitude']),'longitude':float(row['longitude'])})
(GAME/'gallery.server.json').write_text(json.dumps(photos,indent=2)+'\n')
print('Exported 3 development photos, metadata-free and RGB-pixel-identical.')
