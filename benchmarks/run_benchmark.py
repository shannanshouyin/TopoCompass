import argparse,json,os,sys,time,subprocess,select,traceback,fcntl,shutil
from pathlib import Path
PHYSICAL_GPU=int(os.environ.get('BENCHMARK_GPU','4'))
os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_GPU)
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from common import PROJECT,BASE,RUN,GPU4_LOCK,write,append
from evaluation import validate_existing_results
from graph import BoundGraphMap,ValidatedGraphMap
from movement import execute_checked,FailedMoves
from experience import FeaturePlanner,valid_recall
from harness_config import load_config,freeze_protocol
from memory import Memory
from planner import Planner,OperationalError,image_content
from simulator import BenchmarkSimulator

class Backend:
 def __init__(self,run):
  self.root=Path(run);self.log=(self.root/'backend.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(PHYSICAL_GPU),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',TF_CPP_MIN_LOG_LEVEL='3')
  self.proc=subprocess.Popen([os.environ.get('ETP_BACKEND_PYTHON',str(BASE/'envs/etp_backend/bin/python')),str(Path(__file__).with_name('geometry_backend.py'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,universal_newlines=True,bufsize=1,env=env)
  self.read('READY',180)
 def read(self,prefix,timeout):
  end=time.monotonic()+timeout
  while time.monotonic()<end:
   ready,_,_=select.select([self.proc.stdout],[],[],1)
   if ready:
    line=self.proc.stdout.readline().strip()
    if line.startswith(prefix):return line
    if line.startswith('ERROR'):raise OperationalError(line)
   if self.proc.poll() is not None:raise OperationalError('ETP backend exited; see backend.log')
  raise OperationalError('ETP backend timeout')
 def predict(self,rgb,depth):
  p=self.root/'observation.npz';np.savez(p,rgb=rgb,depth=depth);self.proc.stdin.write(json.dumps({'input':str(p)})+'\n');self.proc.stdin.flush();return json.loads(self.read('RESULT ',120)[7:])
 def close(self):
  if self.proc.poll() is None:
   try:self.proc.stdin.write('{"quit":true}\n');self.proc.stdin.flush();self.proc.wait(timeout=15)
   except Exception:self.proc.terminate();self.proc.wait(timeout=15)
  self.log.close()

from decision import choose

def run_case(benchmark,case,root,backend,config=None):
 config=config or load_config()
 started=time.monotonic();root.mkdir(parents=True,exist_ok=True);planner=FeaturePlanner(benchmark,root,config);memory=Memory(root);graph=(ValidatedGraphMap if config['movement_validation'] else BoundGraphMap)(False,.5,True,0);failed_moves=FailedMoves();sim=None;previous=None;feedback=None
 try:
  sim=BenchmarkSimulator(benchmark,case,root);model_steps=0;backend_seconds=0.
  while not sim.done and sim.steps<sim.budget and model_steps<200:
   if shutil.disk_usage(BASE).free<10*1024**3:raise OperationalError('Disk reserve below 10 GiB')
   rgb,depth=sim.observe();wp=backend.predict(rgb,depth);backend_seconds+=wp['elapsed_seconds'];pos,ori=sim.position(),sim.orientation();node,candidates,cand_pos=graph.identify_node(pos,ori,wp['angles'],wp['distances'])
   # Stored embeddings do not affect ETP geometry matching or any GPT decision.
   graph.update_graph(previous,model_steps+1,node,pos,np.zeros(1),candidates,cand_pos,[np.zeros(1) for _ in candidates],None)
   observation={('rgb' if i==0 else 'rgb_'+str(i*30)):rgb[i] for i in range(12)};waypoints={'cand_angles':[wp['angles']],'cand_distances':[wp['distances']],'cand_img_idxes':[wp['view_indices']]}
   panorama=memory.observe(graph,node,model_steps,observation,pos,ori,waypoints);snapshot=memory.snapshot(graph,node,model_steps,pos,ori,sim.instruction,feedback)
   snapshot['primitive_steps_remaining']=sim.budget-sim.steps
   if config['movement_validation']:
    suppressed=failed_moves.suppressed(graph,pos,model_steps);snapshot['suppressed_move_ids']=suppressed
    snapshot['legal_move_ids']=[key for key in snapshot['legal_move_ids'] if key not in suppressed]
   if config['experience_mode']=='on_demand':
    snapshot['memory_tools']={'scopes':['training_prior','episode_memory'],'max_recalls':2,'episode_receipts':len(planner.experience.receipts)}
   if benchmark=='lhpr':snapshot['previous_subtask_stop_declarations']=sim.stops
   decision=choose(planner,memory,snapshot,panorama,model_steps);target=decision['node_id'];before=sim.position();old_steps=sim.steps;old_distance=sim.distance;old_stage=sim.stage
   if config['movement_validation']:
    feedback=execute_checked(sim,graph,node,decision,config);previous=feedback['graph_predecessor']
    failed_moves.record(feedback,model_steps)
    append(root/'movement_receipts.jsonl',dict(feedback,step=model_steps))
   else:
    if decision['action']=='move':
     _,front=graph.front_to_ghost_dist(target);destination=graph.ghost_aug_pos[target].copy()
     for vp in graph.shortest_path[node][front][1:]:sim.move_to(graph.node_pos[vp])
     sim.move_to(destination);graph.delete_ghost(target);previous=front
    else:
     destination=graph.node_pos[target].copy()
     for vp in graph.shortest_path[node][target][1:]:sim.move_to(graph.node_pos[vp])
     sim.stop_stage();previous=target
    feedback={'action':decision['action'],'target_node_id':target,'target_position_snapshot':destination.tolist(),'position_before':before.tolist(),'position_after':sim.position().tolist(),'target_residual_m':float(np.linalg.norm(sim.position()-destination)),'low_level_steps':sim.steps-old_steps,'traveled_distance_m':sim.distance-old_distance,'subtask_stop_declared':sim.stage!=old_stage,'graph_predecessor':previous}
   if config['experience_mode']!='off':planner.experience.record(feedback,model_steps)
   memory.history.append(feedback);model_steps+=1
   write(root/'progress.json',{'high_level_steps':model_steps,'low_level_steps':sim.steps,'stop_declarations':sim.stops,'updated_unix':time.time()})
   write(root.parent.parent/'status.json',{'state':'running','benchmark':benchmark,'case_id':case['case_id'],'high_level_steps':model_steps,'low_level_steps':sim.steps,'updated_unix':time.time(),'pid':os.getpid(),'gpu':PHYSICAL_GPU})
  result={'case_id':case['case_id'],'benchmark':benchmark,'metrics':sim.results(),'usage':planner.usage,'episode_wall_seconds':time.monotonic()-started,'backend_seconds':backend_seconds,'high_level_decisions':model_steps,'harness_config':config,'experience_usage':planner.experience.stats,'movement_validation_counts':{state:sum(f.get('execution_status')==state for f in memory.history) for state in ['reached','blocked','partial']},'termination':'all_stops' if sim.done else 'primitive_budget' if sim.steps>=sim.budget else 'high_level_safety_budget'}
  write(root/'result.json',result);write(root/'status.json',{'state':'completed'});return result
 except Exception as e:
  write(root/'operational_error.json',{'type':type(e).__name__,'error':str(e),'usage':planner.usage,'elapsed_seconds':time.monotonic()-started});raise
 finally:
  if sim is not None:sim.close()
  planner.close()

def aggregate(root,benchmark):
 records=[json.loads(p.read_text()) for p in sorted(root.glob('episodes/*/result.json'))];metrics={};usage={}
 if records:
  for k in ['success','spl','oracle_success','distance_to_goal','path_length','steps_taken','collision_rate']:metrics[k]=sum(x['metrics'][k] for x in records)/len(records)
  if benchmark=='lhpr':
   from vendor.lhpr_metrics import NavigationMetrics
   m=NavigationMetrics()
   for rec in records:
    x=rec['metrics'];m.add_sample(x['success'],sum(x['gt_steps']),sum(x['stage_steps']),x['oracle_success'],x['distance_to_goal'],x['stage_success'],x['gt_steps'],x['stage_start_distances'],x['stage_errors'][:len(x['stage_start_distances'])])
   metrics['lhpr_official']=m.compute()
 for p in list(root.glob('episodes/*/usage.json'))+list(root.glob('incomplete_attempts/*/episodes/*/usage.json')):
  for k,v in json.loads(p.read_text()).items():usage[k]=usage.get(k,0)+v
 result={'benchmark':benchmark,'completed':len(records),'expected':20,'metrics':metrics,'actual_usage':usage,'accepted_episode_wall_seconds':sum(x['episode_wall_seconds'] for x in records),'updated_unix':time.time(),'complete':len(records)==20}
 result['experience_usage']={key:sum(record.get('experience_usage',{}).get(key,0) for record in records) for key in ['queries','training_queries','episode_queries','cache_hits','returned_characters']}
 result['movement_validation_counts']={state:sum(record.get('movement_validation_counts',{}).get(state,0) for record in records) for state in ['reached','blocked','partial']}
 write(root/'summary.json',result)
 if benchmark=='lhpr' and RUN.name=='lhpr_graphfix20_20261206':
  from compare_lhpr_graphfix import report
  report(root)
 return result

def wait_for_resources(root):
 while True:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits']).decode()
  free={int(x.split(',')[0]):int(x.split(',')[1]) for x in raw.strip().splitlines()}
  p=PROJECT/'data/logs/v0_full_val_unseen/status.json'
  r2r=json.loads(p.read_text()) if p.exists() else {}
  initializing=r2r.get('state')=='initializing_workers' and Path('/proc/'+str(r2r.get('coordinator_pid'))).exists()
  if free.get(PHYSICAL_GPU,0)>=8000 and not initializing:return
  write(root/'status.json',{'state':'waiting_for_resources','gpu':PHYSICAL_GPU,'gpu_free_MiB':free.get(PHYSICAL_GPU),'r2r_initializing':initializing,'updated_unix':time.time()})
  time.sleep(15)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--benchmark',choices=['ovon','lhpr','hm3d_v2'],required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--limit',type=int);ap.add_argument('--harness-config',default=os.environ.get('BENCHMARK_HARNESS_CONFIG'));ap.add_argument('--movement-validation',choices=['on','off']);ap.add_argument('--experience-mode',choices=['off','legacy','on_demand']);args=ap.parse_args();benchmark=args.benchmark;config=load_config(args.harness_config,None if args.movement_validation is None else args.movement_validation=='on',args.experience_mode)
 root=RUN/('smoke_'+benchmark if args.smoke else benchmark);root.mkdir(parents=True,exist_ok=True);GPU4_LOCK.parent.mkdir(parents=True,exist_ok=True);lock=GPU4_LOCK.open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 if not args.smoke:freeze_protocol(root,benchmark,config,RUN/(benchmark+'_subset.json'))
 cases=json.loads((RUN/(benchmark+'_subset.json')).read_text())['cases'];started=time.monotonic();backend=None
 session_started=time.time();session_file=root/'sessions'/('%d.json'%int(session_started));write(session_file,{'started_unix':session_started,'smoke':args.smoke})
 try:
  if args.smoke:
   case=cases[0];s=BenchmarkSimulator(benchmark,case,root/'scene_check');rgb,depth=s.observe();write(root/'smoke.json',{'rgb_shape':rgb.shape,'depth_shape':depth.shape,'start_distance':s.initial_distance,'num_stages':s.num_stages});s.close();print('SIM_SMOKE_OK',benchmark,flush=True);return
  validate_existing_results(root,benchmark)
  wait_for_resources(root)
  backend=Backend(root)
  for case in cases[:args.limit]:
   ep=root/'episodes'/case['case_id']
   if (ep/'result.json').exists():continue
   if (ep/'operational_error.json').exists():raise OperationalError('Previous operational error requires inspection: '+case['case_id'])
   wait_for_resources(root)
   result=run_case(benchmark,case,ep,backend,config);print('CASE_COMPLETE',benchmark,case['case_id'],json.dumps(result['metrics']),flush=True);aggregate(root,benchmark)
  summary=aggregate(root,benchmark);summary['session_wall_seconds']=time.monotonic()-started;write(root/'summary.json',summary);write(root/'status.json',{'state':'complete' if summary['complete'] else 'partial','completed':summary['completed'],'updated_unix':time.time()})
 except Exception as e:
  aggregate(root,benchmark);write(root/'status.json',{'state':'paused_error','error_type':type(e).__name__,'error':str(e),'updated_unix':time.time(),'pid':os.getpid()});traceback.print_exc();raise
 finally:
  if backend:backend.close()
  write(session_file,{'started_unix':session_started,'finished_unix':time.time(),'wall_seconds':time.monotonic()-started,'smoke':args.smoke})
if __name__=='__main__':main()
