"""Build the whole library, then evaluate only frozen V0 failures in resumable batches."""
import csv,fcntl,json,os,shutil,subprocess,time,uuid,sys
from pathlib import Path
from .common import ROOT,PROJECT,MODEL,write,read,sha
from .retrieval import Library
from .gpu_resources import query_free,reserved_gpus,acquire_gpu,POLICY
EVAL=ROOT/'evaluation'
SOURCE=Path(os.environ.get('GT_FAILURE_SUBSET',str(PROJECT/'configs/subsets/r2r_v0_failures_577.json')))
BASELINE=Path(os.environ.get('GT_FAILURE_BASELINE',str(PROJECT/'configs/subsets/r2r_v0_failures_baseline.json')))
PY_BUILD=os.environ.get('GT_BUILD_PYTHON',sys.executable)
PY_EVAL=os.environ.get('RSI_PYTHON',sys.executable)

def status(state,**kw):write(ROOT/'campaign_status.json',dict(state=state,pid=os.getpid(),updated_unix=time.time(),**kw))
def accepted():
 records={}
 for p in EVAL.glob('attempts/*/episodes/*/result.json'):
  if (p.parent/'failure.json').exists():raise RuntimeError('Policy/operational failure requires inspection: '+str(p.parent))
  st=p.parent/'status.json'
  if not st.exists() or read(st).get('status')!='completed':continue
  rec=read(p);eid=str(rec['episode_id'])
  if eid in records:raise RuntimeError('Duplicate accepted episode '+eid)
  records[eid]=rec
 return records

def summarize(records,expected):
 usage={'requests':0,'input_tokens':0,'output_tokens':0,'total_tokens':0,'cached_input_tokens':0,'reasoning_tokens':0,'api_seconds':0.,'requests_without_usage':0,'failed_requests':0}
 for ep in EVAL.glob('attempts/*/episodes/*'):
  journal=ep/'request_journal.jsonl';finished=set()
  for p in ep.glob('api/*.json'):
   finished.add(int(p.stem));r=read(p);u=r.get('response',{}).get('usage') or {};usage['requests']+=1
   for k in ['input_tokens','output_tokens','total_tokens']:usage[k]+=u.get(k,0)
   usage['cached_input_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0);usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0);usage['requests_without_usage']+=int(not u);usage['failed_requests']+=int('error' in r);usage['api_seconds']+=r.get('elapsed_seconds',0)
  if journal.exists():
   for line in journal.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if r['request_id'] not in finished:usage['requests']+=1;usage['requests_without_usage']+=1
 metrics={}
 if records:metrics={k:sum(r['metrics'][k] for r in records.values())/len(records) for k in next(iter(records.values()))['metrics']}
 result={'completed':len(records),'expected':len(expected),'complete':set(records)==expected,'metrics':metrics,'actual_evaluation_usage':usage,'accepted_episode_wall_seconds':sum(r['episode_wall_seconds'] for r in records.values()),'scope':'Recovery on frozen 577 V0 failures, NOT whole-val-unseen SR','updated_unix':time.time()}
 write(EVAL/'episode_results.json',records);write(EVAL/'summary.json',result)
 baseline=read(BASELINE)
 with (EVAL/'comparison.csv').open('w') as f:
  w=csv.writer(f);keys=['success','spl','oracle_success','distance_to_goal','ndtw'];w.writerow(['episode_id']+['v0_'+k for k in keys]+['gt_english_'+k for k in keys])
  for eid,r in records.items():w.writerow([eid]+[baseline[eid]['metrics'].get(k) for k in keys]+[r['metrics'].get(k) for k in keys])
 return result

def main():
 ROOT.mkdir(parents=True,exist_ok=True);lock=(ROOT/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);started=time.time();session=ROOT/'sessions'/('campaign_%d.json'%started)
 env=dict(os.environ,PYTHONPATH=str(PROJECT),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GLOG_minloglevel='2',MAGNUM_LOG='quiet',TF_CPP_MIN_LOG_LEVEL='3');env.pop('CUDA_VISIBLE_DEVICES',None)
 try:
  if (ROOT/'PAUSE').exists():raise RuntimeError('PAUSE file exists')
  if not (ROOT/'library/manifest.json').exists():
   status('building_english_library')
   with (ROOT/'build.log').open('a') as log:proc=subprocess.Popen([PY_BUILD,'-m','gt_experience.build','--concurrency','4'],cwd=str(PROJECT),env=env,stdout=log,stderr=subprocess.STDOUT)
   status('building_english_library',builder_pid=proc.pid)
   if proc.wait()!=0:raise RuntimeError('Extraction paused; see build_status.json and job API records')
  library=Library();EVAL.mkdir(exist_ok=True);subset=read(SOURCE);expected={str(e['episode_id']) for e in subset['episodes']};assert len(expected)==577
  manifest={'source_subset_sha256':sha(SOURCE),'library_sha256':library.manifest['sqlite_sha256'],'episodes':577,'model':MODEL,'gpu':'auto','gpu_selection':POLICY,'concurrency':'parallel_to_HM3D_on_distinct_GPU','batch_size':20,'v0_controls_unchanged':True,'v0_source_sha256':{p.name:sha(p) for p in sorted((PROJECT/'gpt_vln').glob('*.py'))},'experience_source_sha256':{p.name:sha(p) for p in sorted((PROJECT/'gt_experience').glob('*.py'))}}
  if (EVAL/'manifest.json').exists():assert read(EVAL/'manifest.json')==manifest,'Evaluation inputs changed'
  write(EVAL/'manifest.json',manifest);shutil.copy2(SOURCE,EVAL/'subset.json')
  while True:
   records=accepted();assert set(records)<=expected;summary=summarize(records,expected)
   if summary['complete']:status('complete',completed=577,summary=summary);break
   if (ROOT/'PAUSE').exists() or (EVAL/'PAUSE').exists():raise RuntimeError('PAUSE file exists')
   free=query_free();excluded=reserved_gpus();selected_gpu,gpu=acquire_gpu(free,excluded)
   if selected_gpu is None:status('waiting_for_gpu_memory',free_mib=free,excluded_live_hm3d_gpus=sorted(excluded),required_mib=10000,completed=len(records));time.sleep(15);continue
   todo=[e for e in subset['episodes'] if str(e['episode_id']) not in records][:20];attempt=EVAL/'attempts'/('%d_%s'%(int(time.time()),uuid.uuid4().hex[:6]));attempt.mkdir(parents=True);part=attempt/'subset.json';write(part,{'name':'frozen_v0_failures','episodes':todo})
   command=[PY_EVAL,'-m','gt_experience.worker','--mode','gpt','--gpu',str(selected_gpu),'--model',MODEL,'--subset',str(part),'--output',str(attempt)]
   write(attempt/'gpu_assignment.json',{'physical_gpu':selected_gpu,'free_mib_at_launch':free[selected_gpu],'policy':POLICY,'excluded_live_hm3d_gpus':sorted(excluded),'assigned_unix':time.time()})
   with (attempt/'worker.log').open('a') as log:
    worker=subprocess.Popen(command,cwd=str(PROJECT),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    status('evaluating_failures',completed=len(records),worker_pid=worker.pid,attempt=str(attempt),gpu=selected_gpu);code=worker.wait()
   fcntl.flock(gpu,fcntl.LOCK_UN);gpu.close();summary=summarize(accepted(),expected)
   if code!=0:raise RuntimeError('Worker paused with code %d; completed episodes preserved'%code)
 except BaseException as error:status('paused_error',error=str(error));raise
 finally:write(session,{'started_unix':started,'finished_unix':time.time(),'wall_seconds':time.time()-started})
if __name__=='__main__':main()
