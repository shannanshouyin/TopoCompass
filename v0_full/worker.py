"""Keep the original V0 prompt/actions, retry transient transport failures in place."""
import sys,time,shutil,os,traceback
from pathlib import Path
from .common import ROOT,read,write,classify
import gpt_vln.runner as v0
from gpt_vln.planner import Planner,ModelRoutingError
from gpt_vln.backend import append_json

class InfrastructurePause(BaseException):pass
class ResilientPlanner(Planner):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);original=self.session.post
  def post(*a,**kw):
   append_json(self.output/'episodes'/self.active_episode/'request_journal.jsonl',{'request_id':self.stats['requests'],'started_unix':time.time()})
   return original(*a,**kw)
  self.session.post=post
 def decide(self,episode_id,step,messages):
  self.active_episode=str(episode_id);cycles=0
  while True:
   try:return super().decide(episode_id,step,messages)
   except ModelRoutingError:raise
   except RuntimeError:
    record=read(self.output/'episodes'/str(episode_id)/'api'/('%05d.json'%self.stats['requests']))
    if classify(record)!='transient':raise InfrastructurePause('Non-retryable API/response error; inspect private API logs')
    cycles+=1;delay=min(600,30*2**min(cycles-1,5))
    write(self.output/'network_wait.json',{'episode_id':str(episode_id),'step':step,'retry_cycle':cycles,'delay_seconds':delay,'last_http_status':record.get('http_status'),'since_unix':time.time()})
    print('NETWORK_WAIT',episode_id,step,delay,flush=True)
    for _ in range(delay):
     if (ROOT/'PAUSE').exists():raise InfrastructurePause('User/coordinator pause during network wait')
     time.sleep(1)
class ResumableTrainer(v0.ComparisonTrainer):
 def _initialize_policy(self,*a,**kw):
  result=super()._initialize_policy(*a,**kw);write(self.output/'READY.json',{'pid':os.getpid(),'time':time.time()});return result
 def rollout(self,*a,**kw):
  if (ROOT/'PAUSE').exists():raise InfrastructurePause('Pause requested at episode boundary')
  if shutil.disk_usage(str(ROOT)).free<5*1024**3:raise InfrastructurePause('Less than 5 GiB free disk; preserve logs and pause')
  return super().rollout(*a,**kw)

def main():
 output=Path(sys.argv[sys.argv.index('--output')+1]).resolve();started=time.monotonic();code=0;reason=None
 v0.Planner=ResilientPlanner;v0.ComparisonTrainer=ResumableTrainer
 try:v0.main()
 except InfrastructurePause as error:code=78;reason=str(error)
 except ModelRoutingError:code=78;reason='Model routing mismatch'
 except KeyboardInterrupt:code=75;reason='Interrupted; completed episodes retained'
 except BaseException as error:code=75;reason=type(error).__name__;traceback.print_exc()
 finally:write(output/'worker_exit.json',{'exit_code':code,'reason':reason,'wall_seconds':time.monotonic()-started,'finished_unix':time.time()})
 raise SystemExit(code)
if __name__=='__main__':main()
