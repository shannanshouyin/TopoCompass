"""Opt-in R2R/RxR runner sharing movement and experience tools with ObjectNav."""
import argparse
import gzip
import hashlib
import json
import os
import random
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from fastdtw import fastdtw
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
from habitat_baselines.utils.common import batch_obs
from habitat_extensions.measures import NDTW
from vlnce_baselines.config.default import get_config
from vlnce_baselines.ss_trainer_ETP_R1 import RLTrainer
from vlnce_baselines.common.utils import extract_instruction_tokens
from gpt_vln.backend import BoundGraphMap, LoggedR1Env, write_json, append_json
from gpt_vln.memory import Memory
from gpt_vln.planner import ModelRoutingError
from gpt_vln.runner import prepare_clip
from experience import FeaturePlanner
from decision import choose as shared_choose
from graph import ValidatedGraphMap
from movement import FailedMoves
from harness_config import load_config,freeze_protocol
from common import PROJECT,sha
from .environment import ValidatedVLNEnv
from .protocol import select_episodes,validate_subset,artifact_hashes,build_config,aggregate_results,validate_task_assets,config_signature



class ComparisonTrainer(RLTrainer):
    def __init__(self,config,args):
        super().__init__(config)
        self.args=args
        self.output=Path(config.RESULTS_DIR)
        self.planner=None
        self.episode_records={}

    def _initialize_policy(self,*args,**kwargs):
        result=super()._initialize_policy(*args,**kwargs)
        # Detect incomplete checkpoint loading rather than silently using random weights.
        state=torch.load(self.config.IL.ckpt_to_load,map_location='cpu')['state_dict']
        normalized={key.replace('net.module.','net.',1):value for key,value in state.items()}
        own=self.policy.state_dict()
        missing=set(own)-set(normalized)
        if missing:
            raise RuntimeError('Incomplete checkpoint: '+repr(sorted(missing)))
        del state,normalized
        return result

    @torch.no_grad()
    def rollout(self,mode,ml_weight=None,sample_ratio=None):
        import shutil
        if (self.output/'PAUSE').exists():
            raise RuntimeError('Pause requested at episode boundary')
        if shutil.disk_usage(self.output).free < 5*1024**3:
            raise RuntimeError('Less than 5 GiB free; pause and preserve logs')
        started=time.monotonic();before=set(self.stat_eps)
        try:
            self.gpt_rollout()
            for episode_id in set(self.stat_eps)-before:
                record={'episode_id':str(episode_id),'benchmark':self.args.benchmark,
                        'metrics':self.stat_eps[episode_id], 'episode_wall_seconds':time.monotonic()-started,
                        'usage':dict(self.planner.usage), 'harness_config':self.args.features,
                        'experience_usage':dict(self.planner.experience.stats)}
                history=json.loads((self.output/'episodes'/str(episode_id)/'execution_history.json').read_text())
                record['movement_validation_counts']={state:sum(row.get('execution_status')==state for row in history) for state in ['reached','blocked','partial']}
                self.episode_records[str(episode_id)]=record
                write_json(self.output/'episodes'/str(episode_id)/'result.json',record)
                print('EPISODE_COMPLETE',self.args.benchmark,episode_id,json.dumps(record),flush=True)
        finally:
            if self.planner is not None:self.planner.close()

    def choose(self,episode_id,step,memory,snapshot,panorama):
        return shared_choose(self.planner,memory,snapshot,panorama,step)

    @torch.no_grad()
    def gpt_rollout(self):
        self.envs.resume_all()
        observations=self.envs.reset()
        episode=self.envs.current_episodes()[0]
        episode_id=str(episode.episode_id)
        memory=Memory(self.output/'episodes'/episode_id)
        memory.root.mkdir(parents=True,exist_ok=True)
        self.planner=FeaturePlanner(self.args.benchmark,memory.root,self.args.features)
        failed_moves=FailedMoves()
        graph=(ValidatedGraphMap if self.args.features['movement_validation'] else BoundGraphMap)(False,self.config.IL.loc_noise,self.config.MODEL.merge_ghost,0)
        self.gmaps=[graph]
        previous=None
        feedback=None
        failed=None
        for step in range(self.max_len):
            raw=observations[0]
            observations=extract_instruction_tokens(observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                max_length=self.config.IL.max_text_len,pad_id=1,task_type=2 if self.args.benchmark=='rxr' else 1)
            batch=batch_obs(observations,self.device)
            batch=apply_obs_transforms_batch(batch,self.obs_transforms)
            waypoints=self.policy.net(mode='waypoint',waypoint_predictor=self.waypoint_predictor,
                                      observations=batch,in_train=False)
            # Retain the original panorama embeddings as geometry-backend compatibility fields.
            vp_inputs=self._vp_feature_variable(waypoints)
            pano,masks=self.policy.net(mode='panorama',**vp_inputs)
            average=(pano*masks.unsqueeze(2)).sum(1)/masks.sum(1,keepdim=True)
            positions,orientations=self.get_pos_ori()
            position,orientation=positions[0],orientations[0]
            node,candidates,candidate_positions=graph.identify_node(position,orientation,
                waypoints['cand_angles'][0],waypoints['cand_distances'][0])
            graph.update_graph(previous,step+1,node,position,average[0],candidates,
                candidate_positions,pano[0][vp_inputs['nav_types'][0]==1],None)
            panorama=memory.observe(graph,node,step,raw,position,orientation,waypoints)
            snapshot=memory.snapshot(graph,node,step,position,orientation,
                                     episode.instruction.instruction_text,feedback)
            # Native R2R/RxR cameras have different fields of view; keep evidence metadata truthful.
            for record in memory.records.values():
                for view in record.get('views',[])+record.get('evidence',[]):
                    view['horizontal_fov']=self.config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV
            if self.args.features['movement_validation']:
                suppressed=failed_moves.suppressed(graph,np.asarray(position),step)
                snapshot['suppressed_move_ids']=suppressed
                snapshot['legal_move_ids']=[key for key in snapshot['legal_move_ids'] if key not in suppressed]
            if self.args.features['experience_mode']=='on_demand':
                snapshot['memory_tools']={'scopes':['training_prior','episode_memory'],'max_recalls':2,
                                          'episode_receipts':len(self.planner.experience.receipts)}
            reason='gpt'
            if step==self.max_len-1 or not graph.ghost_pos:
                decision={'action':'stop','node_id':node}
                reason='navigation_budget' if step==self.max_len-1 else 'no_frontier'
            else:
                decision=self.choose(episode_id,step,memory,snapshot,panorama)
            target=decision['node_id']
            tryout=self.config.IL.tryout and not self.config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING
            if decision['action']=='stop':
                path=graph.shortest_path[node][target][1:]
                action={'act':0,'cur_vp':node,'stop_vp':target,'stop_pos':graph.node_pos[target],
                        'back_path':[(vp,graph.node_pos[vp]) for vp in path],'tryout':tryout}
            else:
                _,front=graph.front_to_ghost_dist(target)
                action={'act':4,'cur_vp':node,'front_vp':front,'front_pos':graph.node_pos[front],
                    'ghost_vp':target,'ghost_pos':graph.ghost_aug_pos[target].copy(),
                    'back_path':[(vp,graph.node_pos[vp]) for vp in graph.shortest_path[node][front][1:]],
                    'tryout':tryout}
                if not self.args.features['movement_validation']:previous=front
                if self.config.MODEL.consume_ghost and not self.args.features['movement_validation']:
                    graph.delete_ghost(target)
                    memory.records[target]['active_for_move']=False
            write_json(memory.root/('step_%02d.json'%step),{'snapshot':snapshot,'decision':decision,
                                                        'reason':reason,'action':action})
            outputs=self.envs.step([{'action':action,'vis_info':None}])
            observation,_,done,info=outputs[0]
            feedback=self.envs.call_at(0,'get_feedback')
            if self.args.features['movement_validation']:
                previous=feedback['graph_predecessor']
                failed_moves.record(feedback,step)
                if decision['action']=='move' and feedback['execution_status']=='reached' and self.config.MODEL.consume_ghost:
                    graph.delete_ghost(target);memory.records[target]['active_for_move']=False
            if self.args.features['experience_mode']!='off':self.planner.experience.record(feedback,step)
            feedback['termination_reason']=reason if done else None
            memory.history.append(feedback)
            write_json(memory.root/'execution_history.json',memory.history)
            write_json(memory.root/'memory.json',memory.records)
            if done:
                gt=np.array(self.gt_data[episode_id]['locations'],dtype=float)
                path=np.array(info['position']['position'])
                distances=np.array(info['position']['distance'])
                length=float(np.linalg.norm(path[1:]-path[:-1],axis=1).sum())
                success=float(distances[-1]<=3)
                ndtw=float(np.exp(-fastdtw(path,gt,dist=NDTW.euclidean_distance)[0]/(len(gt)*3)))
                self.stat_eps[episode_id]={'steps_taken':info['steps_taken'],
                    'distance_to_goal':float(distances[-1]),'success':success,
                    'oracle_success':float((distances<=3).any()),'path_length':length,
                    'collisions':info['collisions']['count']/len(path),
                    'spl':success*float(distances[0])/max(float(distances[0]),length,1e-9),
                    'ndtw':ndtw,'sdtw':ndtw*success,'ghost_cnt':graph.ghost_cnt,'high_level_step':step}
                write_json(memory.root/'status.json',{'status':'failed' if failed else 'completed',
                    'termination_reason':reason,'error':failed,'high_level_actions':step+1})
                if self.pbar is not None:self.pbar.update()
                self.envs.pause_at(0)
                return
            observations=[observation]
        raise RuntimeError('Episode did not terminate at budget')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',choices=['r2r','rxr'],required=True)
    parser.add_argument('--gpu',type=int,default=4)
    parser.add_argument('--subset',help='JSON list of episode IDs or {episodes:[{episode_id:...}]}')
    parser.add_argument('--languages',nargs='+',help='RxR language filter; omitted retains native ETP configuration')
    parser.add_argument('--output',required=True)
    parser.add_argument('--harness-config',default=os.environ.get('BENCHMARK_HARNESS_CONFIG'))
    parser.add_argument('--movement-validation',choices=['on','off'])
    parser.add_argument('--experience-mode',choices=['off','legacy','on_demand'])
    parser.add_argument('--check-only',action='store_true',help='Validate configuration/data/resources; no GPU or API')
    args=parser.parse_args()
    args.features=load_config(args.harness_config, None if args.movement_validation is None else args.movement_validation=='on', args.experience_mode)
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.subset is not None:args.subset=str(Path(args.subset).resolve())
    os.chdir(str(PROJECT))
    config,checkpoint=build_config(args,output)
    selected,selection=select_episodes(config,args.benchmark,args.languages)
    ids=validate_subset(args.subset,selected)
    task_assets=validate_task_assets(config,selected,ids)
    requested={'benchmark':args.benchmark,'episodes':[{'episode_id':key} for key in ids], 'selection':selection}
    selection_path=output/'requested_subset.json'
    if selection_path.exists() and json.loads(selection_path.read_text())!=requested:
        raise RuntimeError('Requested subset changed; use a fresh output directory')
    if not selection_path.exists():write_json(selection_path,requested)
    extra={'native_config':config_signature(config),'checkpoint':checkpoint,'assets':artifact_hashes(config,checkpoint),
           'vln_sources':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
           'v0_sources':{p.name:sha(p) for p in (PROJECT/'gpt_vln').glob('*.py')},
           'task_assets':task_assets,'scoring':{'distance_m':3.,'comparison':'<=','ndtw_distance_m':3.}}
    freeze_protocol(output,args.benchmark,args.features,selection_path,extra)
    (output/'config.yaml').write_text(config.dump())
    if args.check_only:
        write_json(output/'preflight.json',{'state':'validated','benchmark':args.benchmark,'episodes':len(ids),
                   'features':args.features,'GPU_initialized':False,'API_requests':0,'selection':selection,'task_assets':task_assets})
        print('PREFLIGHT_OK',args.benchmark,len(ids),flush=True);return
    records={str(json.loads(p.read_text())['episode_id']):json.loads(p.read_text())
             for p in output.glob('episodes/*/result.json')}
    if set(records)-set(ids):raise RuntimeError('Unexpected completed episodes in output')
    remaining=[key for key in ids if key not in records]
    for key in remaining:
        episode_root=output/'episodes'/key
        if episode_root.exists() and any(episode_root.iterdir()):
            raise RuntimeError('Partial episode requires inspection/archive before retry: '+key)
    if not remaining:
        aggregate_results(output,ids);print('ALL_EPISODES_ALREADY_COMPLETE');return
    if (output/'PAUSE').exists():raise RuntimeError('Run is paused')
    config.defrost();config.EVAL.EPISODE_ID=remaining;config.EVAL.EPISODE_COUNT=len(remaining);config.freeze()
    seed=config.TASK_CONFIG.SEED
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.set_num_threads(1);torch.cuda.set_device(args.gpu)
    started=time.monotonic();prepare_clip(checkpoint)
    trainer=ComparisonTrainer(config,args)
    try:
        trainer.eval()
    except BaseException as error:
        write_json(output/'worker_error.json',{'type':type(error).__name__,'reason':'Evaluation interrupted; inspect episode logs'})
        raise
    finally:
        if hasattr(trainer,'envs'):trainer.envs.close()
        summary=aggregate_results(output,ids)
        append_json(output/'sessions.jsonl',{'wall_seconds':time.monotonic()-started,'completed':summary['completed'],'gpu':args.gpu})
    if set(trainer.episode_records)!=set(remaining):raise RuntimeError('Not all selected episodes completed')
    print('RUN_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
