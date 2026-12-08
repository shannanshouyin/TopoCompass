import json,os,time,hashlib
from pathlib import Path
import numpy as np
PROJECT=Path(os.environ.get('TOPOCOMPASS_PROJECT_ROOT',str(Path(__file__).resolve().parents[1]))).resolve()
BASE=Path(os.environ.get('BENCHMARK_DATA_ROOT',str(PROJECT/'data/benchmarks'))).resolve()
RUN=Path(os.environ.get('BENCHMARK_RUN_ROOT',str(BASE/'runs/unseen20_20261205')))
GPU4_LOCK=BASE/'runs/navigation.lock'
def encode(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,default=encode,indent=2));t.replace(p)
def append(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(d,default=encode)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
