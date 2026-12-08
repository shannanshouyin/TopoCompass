"""Select by free VRAM only; never inspect utilization or terminate other jobs."""
import subprocess,fcntl,json,os
from pathlib import Path
MIN_FREE_MIB=10000
POLICY='max_free_vram_min10000_exclude_live_hm3d_per_gpu_lock'
from .common import PROJECT
BENCHMARK_DATA_ROOT=Path(os.environ.get('BENCHMARK_DATA_ROOT',str(PROJECT/'data/benchmarks'))).resolve()
LOCK_ROOT=Path(os.environ.get('GPU_LOCK_ROOT',str(BENCHMARK_DATA_ROOT/'runs/gpu_locks')))
HM3D_ROOT=Path(os.environ.get('HM3D_RUN_ROOT',str(BENCHMARK_DATA_ROOT/'runs/hm3d_v2_unseen20'))).resolve()
def query_free():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits']).decode()
 return {int(row.split(',')[0]):int(row.split(',')[1]) for row in raw.splitlines() if row.strip()}
def choose_gpu(free,preferred=4,minimum=MIN_FREE_MIB):
 if free.get(preferred,0)>=minimum:return preferred
 eligible=[i for i,n in free.items() if n>=minimum]
 return max(eligible,key=lambda i:(free[i],-i)) if eligible else None

def reserved_gpus():
 reserved=set()
 for name in ['campaign_status.json','hm3d_v2/status.json']:
  p=HM3D_ROOT/name
  if not p.exists():continue
  d=json.loads(p.read_text())
  if d.get('state') not in ['preflight','worker_started','running','waiting_for_resources','waiting_for_navigation_lock']:continue
  pid=d.get('worker_pid',d.get('pid'));gpu=d.get('gpu')
  if pid is None:continue
  try:command=Path('/proc/%d/cmdline'%pid).read_bytes()
  except FileNotFoundError:continue
  if str(HM3D_ROOT).encode() not in command:
   # Portable entrypoints live in the repository; the run root is inherited via env.
   try:environment=Path('/proc/%d/environ'%pid).read_bytes().split(b'\0')
   except (FileNotFoundError,PermissionError):continue
   if ('BENCHMARK_RUN_ROOT='+str(HM3D_ROOT)).encode() not in environment:continue
  if gpu is None:
   assignment=HM3D_ROOT/'gpu_assignment.json'
   if assignment.exists():gpu=json.loads(assignment.read_text())['physical_gpu']
  if gpu is not None:reserved.add(int(gpu))
 return reserved

def acquire_gpu(free,excluded,lock_root=None,minimum=MIN_FREE_MIB):
 directory=Path(lock_root) if lock_root is not None else LOCK_ROOT;directory.mkdir(parents=True,exist_ok=True)
 eligible=sorted((i for i,n in free.items() if n>=minimum and i not in excluded),key=lambda i:(-free[i],i))
 for index in eligible:
  handle=(directory/('gpu_%d.lock'%index)).open('a')
  try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:handle.close();continue
  return index,handle
 return None,None
