"""Save a geographic footprint comparison; points only, not a basemap."""
import os,csv,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
allrows=list(csv.DictReader((ROOT/'data/metadata/train_mainland.csv').open()))
pilot=list(csv.DictReader((ROOT/'audit/pilot_manifest.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
for ax,rows,title in zip(axes,[allrows,pilot],['Available training images · 89,665','Spatial pilot · 10,000 unique sequences']):
 ax.scatter([float(r['longitude']) for r in rows],[float(r['latitude']) for r in rows],s=1.5 if len(rows)>10000 else 3,alpha=.25 if len(rows)>10000 else .5,color='#166c9c',linewidths=0,rasterized=True)
 ax.set_title(title);ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');ax.set_aspect(1/math.cos(math.radians(40)));ax.grid(alpha=.15)
fig.suptitle('Mainland Spain: training-data footprint',fontsize=17)
fig.supxlabel('Round-robin sampling across 0.25° cells, maximum one photo per capture sequence.\nPoint coverage only; no coastline or administrative boundaries shown.',fontsize=10)
fig.savefig(ROOT/'audit/pilot_coverage.png',dpi=180)
