"""Continue the authorized comparison after extraction, then refresh saved analysis."""
import os,time,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
while not (ROOT/'results/data_expansion_v2/extraction.json').exists() or not (ROOT/'results/data_expansion_v2/download_full.json').exists():time.sleep(10)
for name in ['evaluate_expansion_v2.py','report_expansion_v2.py','update_notebook_expansion_v2.py']:
 print('Running',name,flush=True);subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT.parent,check=True)
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.cache/jupyter/runtime');os.environ['IPYTHONDIR']=str(ROOT/'.cache/ipython')
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
p=ROOT/'main.ipynb';nb=nbformat.read(p,4)
km=KernelManager(kernel_name='spain-geolocation',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(ROOT/'.venv/share/jupyter/kernels')]))
NotebookClient(nb,km=km,timeout=60,resources={'metadata':{'path':str(ROOT)}}).execute();nbformat.validate(nb)
assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
nbformat.write(nb,p);print('Executed and saved all read-only notebook cells. EXPANSION COMPLETE.',flush=True)
