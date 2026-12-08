"""Habitat adapters. Ground-truth goals exist only here for offline scoring."""
import math,re,json
from pathlib import Path
import numpy as np
import quaternion
import habitat_sim
import magnum as mn
from common import BASE,write,append
from evaluation import CONFIG_REVISION, success_distance
from geometry_shim import quaternion_rotate_vector

class BenchmarkSimulator:
 def __init__(self,benchmark,case,root,render=True):
  self.success_distance=success_distance(benchmark)
  self.benchmark=benchmark;self.case=case;self.root=Path(root);self.steps=0;self.distance=0.;self.collisions=0;self.stage=0;self.stops=0;self.done=False;self.budget=500;self.successes=[];self.stage_steps=[];self.stage_errors=[];self.stage_start_step=0;self.gt_path=[];self.oracles=[]
  if benchmark in ('ovon','hm3d_v2'):
   e=case['episode'];scene=next(s for s in Path(e['scene_id']).parts if len(s)>6 and s[:5].isdigit() and s[5]=='-');height=1.31 if benchmark=='ovon' else .88;self.instruction='Find a '+e['object_category']+'.';position=e['start_position'];rotation=e['start_rotation'];self.num_stages=1
  else:
   t=case['task'];scene=t['Scene'];height=.5 if t['Robot']=='spot' else 1.;self.instruction=t['Task instruction'];position=t['Start pos'];rotation=[0,math.sin(math.pi/4),0,math.cos(math.pi/4)];self.target_specs=[]
   for item in t['Subtask list']:
    m=re.fullmatch(r"Move_to\(['\"](.+)_([0-9]+)['\"]\)",item)
    if m:self.target_specs.append((m.group(1),m.group(2)))
   self.num_stages=len(self.target_specs)
   if not self.num_stages:raise RuntimeError('No LHPR navigation stages')
  scene_path=BASE/'scene_datasets/hm3d/val'/scene/(scene.split('-',1)[1]+'.basis.glb')
  conf=habitat_sim.SimulatorConfiguration();conf.gpu_device_id=0;conf.scene_id=str(scene_path);conf.scene_dataset_config_file=str(BASE/'scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json');conf.enable_physics=False;conf.allow_sliding=True;conf.create_renderer=render
  ac=habitat_sim.agent.AgentConfiguration()
  if benchmark in ('ovon','hm3d_v2'):ac.height=1.41 if benchmark=='ovon' else .88;ac.radius=.17 if benchmark=='ovon' else .1
  specs=[]
  # Preserve V0 panoramic RGB-D sensing and learned waypoint input geometry.
  for i in range(12):
   for kind,res,typ in [('rgb',224,habitat_sim.SensorType.COLOR),('depth',256,habitat_sim.SensorType.DEPTH)]:
    spec=habitat_sim.CameraSensorSpec();spec.uuid=kind+str(i);spec.sensor_type=typ;spec.resolution=[res,res];spec.hfov=90;spec.position=mn.Vector3(0,height,0);spec.orientation=mn.Vector3(0,math.radians(i*30),0);specs.append(spec)
  ac.sensor_specifications=specs if render else [];ac.action_space={n:habitat_sim.agent.ActionSpec(n,habitat_sim.agent.ActuationSpec(amount=a)) for n,a in [('move_forward',.25),('turn_left',30.),('turn_right',30.)]}
  self.sim=habitat_sim.Simulator(habitat_sim.Configuration(conf,[ac]));self.sim.seed(100);self.agent=self.sim.initialize_agent(0)
  if benchmark in ('ovon','hm3d_v2'):
   nav=habitat_sim.NavMeshSettings();nav.set_defaults();nav.agent_height=ac.height;nav.agent_radius=ac.radius
   if benchmark=='ovon':nav.agent_max_climb=.1;nav.cell_height=.05
   if not self.sim.recompute_navmesh(self.sim.pathfinder,nav,include_static_objects=False):raise RuntimeError(benchmark+' navmesh recompute failed')
  state=habitat_sim.AgentState();state.position=np.array(position,dtype=np.float32);state.rotation=np.quaternion(rotation[3],rotation[0],rotation[1],rotation[2]);self.agent.set_state(state)
  if not self.sim.pathfinder.is_navigable(state.position):
   snap=self.sim.pathfinder.snap_point(state.position)
   if not np.all(np.isfinite(snap)) or np.linalg.norm(snap-state.position)>.15:raise RuntimeError('Dataset start incompatible with navmesh')
   # Preserve the actual supplied start, as Habitat does. Do not relocate to simplify cases.
  self.goals=[]
  if benchmark in ('ovon','hm3d_v2'):
   points=[vp['agent_state']['position'] for g in case['goals'] for vp in g['view_points']]
   if not points:raise RuntimeError(benchmark+' episode has no goal viewpoints')
   self.goals=[np.asarray(points,dtype=np.float32)]
  else:
   semantic=self.sim.semantic_scene
   for category,region_id in self.target_specs:
    objs=[o for region in semantic.regions if region.id[1:]==region_id for o in region.objects if o.category.name()==category]
    points=[self.sim.pathfinder.snap_point(o.aabb.center) for o in objs];points=[p for p in points if np.all(np.isfinite(p))]
    if not points:raise RuntimeError('Missing LHPR semantic target in required region')
    self.goals.append(np.asarray(points,dtype=np.float32))
  self.oracles=[False]*self.num_stages;self.trajectory=[self.position().tolist()];self.gt_path=[self.goal_distance(0)];self.initial_distance=self.gt_path[0]
  if not math.isfinite(self.initial_distance):raise RuntimeError('Unreachable initial goal in supplied episode')
  self.update_oracle()
  write(self.root/'simulator_config.json',{'benchmark':benchmark,'success_distance_m':self.success_distance,'success_comparison':'<','evaluation_config_revision':CONFIG_REVISION,'habitat_sim':getattr(habitat_sim,'__version__','unknown'),'scene':scene,'sensor_height':height,'agent_height':ac.height,'agent_radius':ac.radius,'rgb_resolution':224,'depth_resolution':256,'hfov':90,'panorama_views':12,'allow_sliding':True,'max_episode_steps':self.budget,'step_m':.25,'turn_deg':30,'initial_position':position,'initial_rotation_xyzw':rotation,'observation_protocol':'ETP panoramic RGB-D; differs from benchmark baselines sensor budget'})
 def position(self):return self.agent.get_state().position.copy()
 def orientation(self):
  q=self.agent.get_state().rotation;return np.array([q.x,q.y,q.z,q.w])
 def goal_distance(self,stage=None):
  stage=self.stage if stage is None else stage;path=habitat_sim.MultiGoalShortestPath();path.requested_start=self.position();path.requested_ends=self.goals[stage];self.sim.pathfinder.find_path(path);return float(path.geodesic_distance)
 def update_oracle(self):
  if self.stage<self.num_stages and self.goal_distance()<self.success_distance:self.oracles[self.stage]=True
 def observe(self):
  obs=self.sim.get_sensor_observations();rgb=np.stack([obs['rgb'+str(i)][:,:,:3] for i in range(12)]);depth=np.stack([np.clip(obs['depth'+str(i)],0,10)[...,None]/10 for i in range(12)]).astype(np.float32);return rgb,depth
 def primitive(self,action):
  if self.done or self.steps>=self.budget:return False
  before=self.position();self.agent.act(action);after=self.position();self.steps+=1;dist=float(np.linalg.norm(after-before));self.distance+=dist;collision=action=='move_forward' and dist<.24;self.collisions+=int(collision);self.trajectory.append(after.tolist());self.update_oracle()
  append(self.root/'low_level.jsonl',{'step':self.steps,'stage':self.stage,'action':action,'before':before,'after':after,'collision_heuristic':collision})
  return True
 def move_to(self,point):
  from vendor.graph_utils import calculate_vp_rel_pos_fts,heading_from_quaternion
  ang,_,_=calculate_vp_rel_pos_fts(self.position(),point,heading_from_quaternion(self.orientation()))
  delta=np.asarray(point)-self.position();distance=max(float(np.sqrt(delta[0]**2+delta[2]**2)),1e-8)
  ang=ang%(2*math.pi)
  deg=round(math.degrees(ang)/30)*30
  if 180<deg<=360:deg-=360
  for _ in range(abs(int(deg//30))):
   if not self.primitive('turn_left' if deg>=0 else 'turn_right'):return
  for _ in range(int(distance//.25)):
   if not self.primitive('move_forward'):return
 def stop_stage(self):
  if self.steps>=self.budget:return False
  self.steps+=1;self.stops+=1;d=self.goal_distance();success=d<self.success_distance;self.successes.append(bool(success));self.stage_errors.append(d);self.stage_steps.append(self.steps-self.stage_start_step);self.stage_start_step=self.steps
  append(self.root/'scoring.jsonl',{'stage':self.stage,'action':'stop','distance':d,'success':success,'step':self.steps});self.stage+=1
  if self.stage==self.num_stages:self.done=True
  else:self.gt_path.append(self.goal_distance());self.update_oracle()
  return True
 def results(self):
  errors=list(self.stage_errors);steps=list(self.stage_steps);success=list(self.successes)
  for i in range(self.stage,self.num_stages):
   errors.append(self.goal_distance(i));steps.append(self.steps-self.stage_start_step if i==self.stage else 0);success.append(False)
  result={'success_distance_m':self.success_distance,'success_comparison':'<','evaluation_config_revision':CONFIG_REVISION,'success':float(all(success)),'oracle_success':float(all(self.oracles)),'distance_to_goal':float(np.mean(errors)),'path_length':self.distance,'steps_taken':self.steps,'collision_rate':self.collisions/max(1,self.steps),'stages':self.num_stages,'stages_stopped':self.stops,'stage_success':success,'stage_oracle':self.oracles,'stage_errors':errors,'stage_steps':steps,'initial_distance':self.initial_distance}
  if self.benchmark in ('ovon','hm3d_v2'):result['spl']=float(all(success))*self.initial_distance/max(self.initial_distance,self.distance,1e-9)
  else:
   from vendor.lhpr_metrics import NavigationMetrics
   gt=self.case['task']['gt_step'];m=NavigationMetrics();entered_errors=errors[:len(self.gt_path)];result['all_stage_final_distance_mean']=result['distance_to_goal'];result['distance_to_goal']=float(np.mean(entered_errors));result['scoring_revision']='lhpr-ne-entered-stages-v1';m.add_sample(all(success),sum(gt),sum(steps),all(self.oracles),result['distance_to_goal'],success,gt,self.gt_path,entered_errors);result['lhpr_metrics']=m.compute();result['spl']=m.spl();result['gt_steps']=gt;result['stage_start_distances']=self.gt_path
  write(self.root/'trajectory.json',self.trajectory);return result
 def close(self):self.sim.close()
