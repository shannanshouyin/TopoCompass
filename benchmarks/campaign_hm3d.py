"""Choose a GPU with sufficient free VRAM, validate the frozen HM3D-v2 subset, then run it serially."""
import csv, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
SOURCE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('BENCHMARK_DATA_ROOT',str(SOURCE.parent/'data/benchmarks'))).resolve()
ROOT=Path(os.environ.get('BENCHMARK_RUN_ROOT',str(BASE/'runs/hm3d_v2_unseen20'))).resolve()
os.environ.update(BENCHMARK_RUN_ROOT=str(ROOT),BENCHMARK_EVALUATION_CONFIG=str(ROOT/'evaluation_config.json'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',PYTHONUNBUFFERED='1',TF_CPP_MIN_LOG_LEVEL='3')
sys.path.insert(0,str(SOURCE))
from common import write,GPU4_LOCK,sha
from gpu_resources import query_free,choose_gpu,POLICY

def status(state,**extra):
 write(ROOT/'campaign_status.json',dict(state=state,pid=os.getpid(),updated_unix=time.time(),**extra))

def preflight(cases):
 import numpy as np
 from simulator import BenchmarkSimulator
 from run_benchmark import wait_for_resources
 rows=[]
 for case in cases:
  wait_for_resources(ROOT/'preflight')
  status('preflight',gpu=int(os.environ['BENCHMARK_GPU']),completed=len(rows),expected=len(cases),case_id=case['case_id'])
  s=BenchmarkSimulator('hm3d_v2',case,ROOT/'preflight'/case['case_id'])
  try:
   rgb,depth=s.observe()
   assert rgb.shape==(12,224,224,3) and depth.shape==(12,256,256,1)
   assert np.isfinite(depth).all() and s.num_stages==1
   assert s.success_distance==1 and s.budget==500
   assert s.instruction=='Find a '+case['episode']['object_category']+'.'
   assert np.allclose(s.position(),case['episode']['start_position'])
   rows.append({'case_id':case['case_id'],'initial_distance':s.initial_distance,'goal_viewpoints':len(s.goals[0]),'rgb_shape':list(rgb.shape),'depth_shape':list(depth.shape),'passed':True})
  finally:s.close()
  write(ROOT/'preflight.json',{'complete':len(rows)==len(cases),'cases':rows,'subset_sha256':sha(ROOT/'hm3d_v2_subset.json')})

def export_results():
 rows=[]
 for p in sorted((ROOT/'hm3d_v2/episodes').glob('*/result.json')):
  d=json.loads(p.read_text());rows.append({'case_id':d['case_id'],**{k:d['metrics'][k] for k in ['success','spl','oracle_success','distance_to_goal','path_length','steps_taken']},**{k:d['usage'].get(k,0) for k in ['requests','input_tokens','output_tokens','total_tokens']},'episode_wall_seconds':d['episode_wall_seconds']})
 if rows:
  with (ROOT/'case_results.csv').open('w') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
 campaign=(ROOT/'campaign.lock').open('a');fcntl.flock(campaign,fcntl.LOCK_EX|fcntl.LOCK_NB)
 started=time.time();protocol=json.loads((ROOT/'protocol.json').read_text())
 for name,digest in protocol['source_hashes'].items():
  assert sha(SOURCE/name)==digest,'Frozen source changed: '+name
 cases=json.loads((ROOT/'hm3d_v2_subset.json').read_text())['cases'];assert len(cases)==20
 GPU4_LOCK.parent.mkdir(parents=True,exist_ok=True);gpu=GPU4_LOCK.open('a')
 while True:
  free=query_free();selected_gpu=choose_gpu(free)
  if selected_gpu is None:
   status('waiting_for_gpu_memory',free_mib=free,required_mib=10000,completed=0,expected=20);time.sleep(30);continue
  try:fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   status('waiting_for_navigation_lock',free_mib=free,completed=0,expected=20);time.sleep(30);continue
  try:
   free=query_free();selected_gpu=choose_gpu(free)
   if selected_gpu is None:continue
   os.environ['BENCHMARK_GPU']=str(selected_gpu);os.environ['CUDA_VISIBLE_DEVICES']=str(selected_gpu)
   write(ROOT/'gpu_assignment.json',{'physical_gpu':selected_gpu,'free_mib_at_launch':free[selected_gpu],'policy':POLICY,'assigned_unix':time.time()})
   old=json.loads((ROOT/'preflight.json').read_text()) if (ROOT/'preflight.json').exists() else {}
   if not old.get('complete') or old.get('subset_sha256')!=sha(ROOT/'hm3d_v2_subset.json'):preflight(cases)
  finally:fcntl.flock(gpu,fcntl.LOCK_UN)
  break
 with (ROOT/'run.log').open('a') as log:
  proc=subprocess.Popen([sys.executable,str(SOURCE/'run_benchmark.py'),'--benchmark','hm3d_v2'],env=dict(os.environ),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  status('worker_started',worker_pid=proc.pid,gpu=selected_gpu,expected=20)
  code=proc.wait()
 export_results()
 summary=json.loads((ROOT/'hm3d_v2/summary.json').read_text()) if (ROOT/'hm3d_v2/summary.json').exists() else {}
 status('complete' if code==0 and summary.get('complete') else 'paused_error',exit_code=code,completed=summary.get('completed',0),expected=20,campaign_wall_seconds=time.time()-started,summary_path=str(ROOT/'hm3d_v2/summary.json'))

if __name__=='__main__':
 try:main()
 except Exception as e:
  status('paused_error',error_type=type(e).__name__,error=str(e));traceback.print_exc();raise
