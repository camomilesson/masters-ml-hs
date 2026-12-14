import csv,json,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
summary={}; sets={}
for split in ('train','test'):
 rows=list(csv.DictReader((ROOT/'data'/'metadata'/f'{split}_spain.csv').open()))
 excluded={'Balearic Islands','Canary Islands','Ceuta','Melilla'}
 selected=[r for r in rows if r['region'] not in excluded and 35.9<=float(r['latitude'])<=43.85 and -9.6<=float(r['longitude'])<=3.4]
 ids={r['id'] for r in selected}; sets[split]=selected
 with (ROOT/'data'/'metadata'/f'{split}_mainland.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(selected)
 matches=[]; indexbytes=0; allbytes=0
 for path in sorted((ROOT/'audit').glob(f'images_{split}_*.json')):
  archive=json.loads(path.read_text());indexbytes+=archive['index_bytes'];allbytes+=archive['size']
  for e in archive['entries']:
   ident=Path(e['name']).stem
   if ident in ids: matches.append(dict(id=ident,archive=archive['path'],**e))
 with (ROOT/'data'/'metadata'/f'{split}_download.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=matches[0]);w.writeheader();w.writerows(matches)
 summary[split]={'spain':len(rows),'mainland':len(selected),'regions':dict(sorted(Counter(r['region'] for r in selected).items())),'excluded_regions':dict(Counter(r['region'] for r in rows if r['id'] not in ids)),'unique_ids':len(ids),'unique_sequences':len({r['sequence'] for r in selected}),'top_creators':Counter(r['creator_username'] for r in selected).most_common(5),'archive_matches':len(matches),'missing_images':len(ids-{m['id'] for m in matches}),'archives_needed':len({m['archive'] for m in matches}),'compressed_image_bytes':sum(m['compressed'] for m in matches),'image_bytes':sum(m['uncompressed'] for m in matches),'index_transfer_bytes':indexbytes,'whole_archive_bytes':allbytes,'half_degree_cells':len({(math.floor(float(r['latitude'])*2),math.floor(float(r['longitude'])*2)) for r in selected})}
summary['overlap']={k:len({r[k] for r in sets['train']} & {r[k] for r in sets['test']}) for k in ('id','sequence','creator_username')}
(ROOT/'audit'/'coverage.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
