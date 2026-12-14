"""Deterministic spatial round-robin pilot, at most one photo per sequence."""
import csv,json,random,math
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
rng=random.Random(20261211)
meta=list(csv.DictReader((ROOT/'data/metadata/train_mainland.csv').open()))
archive={r['id']:r for r in csv.DictReader((ROOT/'data/metadata/train_download.csv').open())}
cells=defaultdict(list)
for r in meta:
 cell=(math.floor(float(r['latitude'])*4),math.floor(float(r['longitude'])*4))
 cells[cell].append(r)
for rows in cells.values(): rng.shuffle(rows)
keys=sorted(cells);rng.shuffle(keys); chosen=[];sequences=set()
while len(chosen)<10000:
 before=len(chosen)
 for key in keys:
  rows=cells[key]
  while rows and rows[-1]['sequence'] in sequences: rows.pop()
  if not rows: continue
  r=rows.pop();sequences.add(r['sequence'])
  chosen.append({k:r[k] for k in ('id','latitude','longitude','region','sequence') } | {'cell_lat':key[0],'cell_lon':key[1]} | archive[r['id']])
  if len(chosen)==10000: break
 if len(chosen)==before: raise RuntimeError('Insufficient unique sequences')
# Shuffle processing order so throughput pilots span the selected geography.
rng.shuffle(chosen)
with (ROOT/'audit/pilot_manifest.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=chosen[0]);w.writeheader();w.writerows(chosen)
summary={'seed':20261211,'selection':'round-robin across occupied 0.25-degree latitude/longitude cells, globally unique capture sequences','images':len(chosen),'unique_sequences':len(sequences),'occupied_cells':len({(r['cell_lat'],r['cell_lon']) for r in chosen}),'available_cells':len(cells),'regions':dict(sorted(Counter(r['region'] for r in chosen).items())),'jpeg_bytes':sum(int(r['uncompressed']) for r in chosen),'archives':len({r['archive'] for r in chosen})}
(ROOT/'audit/pilot_selection.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
