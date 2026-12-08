"""Sequential 100-episode batches, up to four workers, durable episode-level resume."""
import os,sys,subprocess,time,fcntl,signal
from pathlib import Path
from .common import ROOT,read,write,sha,live,accepted,aggregate

def status(state,**fields):write(ROOT/'status.json',dict(state=state,updated_unix=time.time(),coordinator_pid=os.getpid(),**fields))
def pause(reason):
 (ROOT/'PAUSE').write_text(reason+'\n');status('pausing',reason=reason)
def gpu_choice(used):
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits']).decode()
 free={int(row.split(',')[0]):int(row.split(',')[1]) for row in raw.strip().splitlines()}
 candidates=[g for g in free if g not in used and free[g]>=6500]
 return max(candidates,key=lambda g:free[g]) if candidates else None

def main():
 lock=(ROOT/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=read(ROOT/'plan.json');assert all(sha(p)==h for p,h in plan['source_hashes'].items()),'Frozen V0 source changed'
 session_started=time.time();session=ROOT/'sessions'/('%d.json'%int(session_started));write(session,{'started_unix':session_started})
 def stop_handler(*_):pause('Coordinator stop requested; resume after removing PAUSE')
 signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
 try:
  # Adopt surviving workers after a coordinator restart instead of launching duplicates.
  while True:
   alive=[read(p) for p in (ROOT/'attempts').glob('*/worker*/process.json') if live(read(p)['pid'],p.parent)]
   if not alive:break
   aggregate();status('adopting_existing_workers',pids=[r['pid'] for r in alive]);time.sleep(15)
  for batch in plan['batches']:
   manifest=read(batch['manifest']);ids={e['episode_id'] for e in manifest['episodes']};no_progress=0
   while True:
    summary=aggregate();records,_=accepted();remaining=[e for e in manifest['episodes'] if e['episode_id'] not in records]
    if not remaining:
     part={eid:records[eid] for eid in ids};u={};windows=[]
     for r in part.values():
      for k,v in r['usage'].items():u[k]=u.get(k,0)+v
     for attempt in (ROOT/'attempts').glob(batch['name']+'_attempt_*'):
      starts=[read(p)['started_unix'] for p in attempt.glob('worker*/process.json')];ends=[read(p)['finished_unix'] for p in attempt.glob('worker*/worker_exit.json')]
      if starts and ends:windows.append(max(ends)-min(starts))
     write(ROOT/'batch_results'/(batch['name']+'.json'),{'episodes':len(part),'metrics':{k:sum(r['metrics'][k] for r in part.values())/len(part) for k in next(iter(part.values()))['metrics']},'accepted_episode_usage':u,'attempt_wall_seconds':sum(windows),'episode_results':part});break
    if (ROOT/'PAUSE').exists():status('paused',batch=batch['name'],completed=summary['episodes'],reason=(ROOT/'PAUSE').read_text().strip());return
    attempts=list((ROOT/'attempts').glob(batch['name']+'_attempt_*'));number=max([int(p.name.rsplit('_',1)[1]) for p in attempts]+[0])+1
    run=ROOT/'attempts'/('%s_attempt_%04d'%(batch['name'],number));run.mkdir();jobs=[];used=[];before=len(records)
    env=dict(os.environ,PYTHONPATH='.',PYTHONUNBUFFERED='1',GLOG_minloglevel='2',MAGNUM_LOG='quiet',TF_CPP_MIN_LOG_LEVEL='3')
    for i in range(min(4,len(remaining))):
     if (ROOT/'PAUSE').exists():break
     gpu=gpu_choice(used)
     if gpu is None:
      if jobs:break # Run available partitions now; unfinished IDs are picked up next round.
      status('waiting_for_gpu',batch=batch['name'],completed=summary['episodes']);time.sleep(60);break
     # Assign from remaining without omitting work when fewer than four GPUs are available.
     subset=run/('subset_worker%d.json'%i);write(subset,dict(manifest,episodes=remaining[i::4]))
     out=run/('worker%d'%i);out.mkdir();log=(out/'worker.log').open('w')
     command=[sys.executable,'-m','v0_full.worker','--mode','gpt','--gpu',str(gpu),'--model',plan['model'],'--subset',str(subset),'--output',str(out)]
     proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);used.append(gpu)
     write(out/'process.json',{'pid':proc.pid,'gpu':gpu,'output':str(out),'started_unix':time.time()});jobs.append((proc,log,out))
     status('initializing_workers',batch=batch['name'],attempt=number,completed=summary['episodes'],pids=[p.pid for p,_,_ in jobs]);print('START',batch['name'],number,i,gpu,proc.pid,flush=True)
     started=time.monotonic()
     while proc.poll() is None and not (out/'READY.json').exists():
      if time.monotonic()-started>600:
       pause('Worker initialization exceeded 10 minutes; inspect worker logs');break
      time.sleep(2)
     if proc.poll() is not None and proc.returncode==78:pause(read(out/'worker_exit.json')['reason']);break
    if not jobs:continue
    while any(p.poll() is None for p,_,_ in jobs):
     summary=aggregate()
     for p,_,out in jobs:
      if (out/'worker_exit.json').exists() and read(out/'worker_exit.json')['exit_code']==78:pause(read(out/'worker_exit.json')['reason'])
      if list((out/'episodes').glob('*/failure.json')):pause('V0 returned an operational decision failure; inspect it, do not retry navigation outcomes selectively')
     status('pausing' if (ROOT/'PAUSE').exists() else 'running',batch=batch['name'],attempt=number,completed=summary['episodes'],new_completed=summary['new_completed_episodes'],pids=[p.pid for p,_,_ in jobs if p.poll() is None])
     time.sleep(15)
    for p,log,out in jobs:
     log.close()
     if (out/'worker_exit.json').exists() and read(out/'worker_exit.json')['exit_code']==78:pause(read(out/'worker_exit.json')['reason'])
     if list((out/'episodes').glob('*/failure.json')):pause('Operational decision failure requires inspection')
     # Habitat subprocesses must not remain after an abnormally terminated worker.
     if p.returncode not in [0,78]:
      try:os.killpg(p.pid,signal.SIGTERM)
      except ProcessLookupError:pass
    count=len(accepted()[0]);no_progress=no_progress+1 if count==before else 0
    if no_progress>=3:pause('Three worker rounds without a completed episode; inspect logs before resuming')
    if count<len(ids)+20 and any(p.returncode for p,_,_ in jobs):time.sleep(30)
  write(session,{'started_unix':session_started,'finished_unix':time.time(),'wall_seconds':time.time()-session_started})
  summary=aggregate();assert summary['complete']
  from .report import export
  export();status('complete',completed=summary['episodes']);print('ALL_COMPLETE',summary['episodes'],flush=True)
 finally:write(session,{'started_unix':session_started,'finished_unix':time.time(),'wall_seconds':time.time()-session_started})
if __name__=='__main__':main()
