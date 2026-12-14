"""Stream official metadata; retain Spanish rows without saving global CSVs."""
import csv, io, json, time, urllib.request
from pathlib import Path
from collections import Counter
BASE='https://huggingface.co/datasets/osv5m/osv5m/resolve/main/'
ROOT=Path(__file__).resolve().parents[1]
summary={}
for split in ('test','train'):
    # Cache-busting avoids intermediary caches serving a previous Range response.
    url=BASE+split+'.csv?download=true&audit='+str(time.time_ns())
    response=urllib.request.urlopen(url,timeout=120)
    if response.status != 200: raise RuntimeError(f'Expected full stream, got {response.status}')
    reader=csv.DictReader(io.TextIOWrapper(response,encoding='utf-8',newline=''))
    rows=0; spanish=[]
    for row in reader:
        rows+=1
        if row['country']=='ES': spanish.append(row)
    # ES country label plus mainland bounds excludes islands and African enclaves.
    # Audit region names as an independent cross-check of this operational filter.
    mainland=[r for r in spanish if r['region'] not in {'Balearic Islands','Canary Islands','Ceuta','Melilla'} and 35.9<=float(r['latitude'])<=43.85 and -9.6<=float(r['longitude'])<=3.4]
    mainland_ids={r['id'] for r in mainland}
    for name,data in [('spain',spanish),('mainland',mainland)]:
        path=ROOT/'data'/'metadata'/f'{split}_{name}.csv'
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=reader.fieldnames); w.writeheader(); w.writerows(data)
    summary[split]={'global_rows':rows,'spain_rows':len(spanish),'mainland_rows':len(mainland),'regions':dict(Counter(r['region'] for r in mainland)),'excluded_regions':dict(Counter(r['region'] for r in spanish if r['id'] not in mainland_ids)),'bounds':{k:[min(float(r[k]) for r in mainland),max(float(r[k]) for r in mainland)] for k in ('latitude','longitude')},'unique_ids':len({r['id'] for r in mainland}),'unique_sequences':len({r['sequence'] for r in mainland}),'creators':Counter(r['creator_username'] for r in mainland).most_common(10)}
    print(split,json.dumps(summary[split]),flush=True)
    (ROOT/'audit'/'metadata_summary.json').write_text(json.dumps(summary,indent=2))
