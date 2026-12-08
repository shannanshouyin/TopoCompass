import hashlib,json,os,time
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('GT_EXPERIENCE_ROOT',str(PROJECT/'data/logs/gt_english_v1_20261206'))).resolve()
MODEL='gpt-6.2-sol'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.%d.tmp'%os.getpid());t.write_text(json.dumps(x,ensure_ascii=False,indent=2));t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
