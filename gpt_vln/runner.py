"""Run a fixed subset with the original policy or GPT high-level decisions."""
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
from .backend import BoundGraphMap, LoggedR1Env, write_json, append_json
from .memory import Memory
from .planner import Planner, ModelRoutingError, image_content


def prepare_clip(checkpoint):
    """Use the CLIP state contained in the evaluated checkpoint during construction."""
    import clip
    cache=Path('work/gpt_vln/clip_checkpoint.pt')
    if not cache.exists():
        state=torch.load(checkpoint,map_location='cpu')['state_dict']
        prefix=next(key.split('rgb_encoder.model.')[0]+'rgb_encoder.model.'
                    for key in state if 'rgb_encoder.model.' in key)
        weights={key[len(prefix):]:value for key,value in state.items() if key.startswith(prefix)}
        if not weights:
            raise RuntimeError('Checkpoint has no CLIP weights')
        cache.parent.mkdir(parents=True,exist_ok=True)
        torch.save(weights,str(cache))
        del state,weights
    original=clip.load
    def load(name,device='cpu',**kwargs):
        if name=='ViT-B/32':
            model=clip.model.build_model(torch.load(str(cache),map_location='cpu')).to(device)
            return model,None
        return original(name,device=device,**kwargs)
    clip.load=load


class ComparisonTrainer(RLTrainer):
    def __init__(self,config,args):
        super().__init__(config)
        self.args=args
        self.output=Path(config.RESULTS_DIR)
        self.planner=Planner(args.api_file,args.model,self.output) if args.mode=='gpt' else None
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
        started=time.monotonic()
        before=set(self.stat_eps)
        usage_before=deepcopy(self.planner.stats) if self.planner else {}
        if self.args.mode=='baseline':
            super().rollout(mode,ml_weight,sample_ratio)
        else:
            self.gpt_rollout()
        elapsed=time.monotonic()-started
        for episode_id in set(self.stat_eps)-before:
            usage={key:self.planner.stats[key]-usage_before[key] for key in usage_before} if self.planner else {
                'requests':0,'input_tokens':0,'output_tokens':0,'total_tokens':0,'api_seconds':0.0}
            record={'episode_id':episode_id,'metrics':self.stat_eps[episode_id],
                    'episode_wall_seconds':elapsed,'usage':usage}
            self.episode_records[str(episode_id)]=record
            write_json(self.output/'episodes'/str(episode_id)/'result.json',record)
            write_json(self.output/'episode_results.json',self.episode_records)
            print('EPISODE_COMPLETE',self.args.mode,episode_id,json.dumps(record),flush=True)

    def choose(self,episode_id,step,memory,snapshot,panorama):
        paths=[panorama]
        messages=[{'role':'user','content':[
            {'type':'input_text','text':json.dumps(snapshot,default=lambda v:np.asarray(v).tolist())},
            image_content(panorama)]}]
        inspections=0
        corrections=0
        while True:
            context_path=self.output/'episodes'/episode_id/('context_%02d_%d_%d.json'%(step,inspections,corrections))
            write_json(context_path,{'snapshot':snapshot,'image_paths':paths,'inspect_count':inspections})
            decision=self.planner.decide(episode_id,step,messages)
            action,target=decision['action'],decision['node_id']
            legal={'move':snapshot['legal_move_ids'],'stop':snapshot['legal_stop_ids'],
                   'inspect':snapshot['legal_inspect_ids'] if inspections<2 else []}
            messages.append({'role':'assistant','content':[{'type':'output_text','text':json.dumps(decision)}]})
            if target not in legal.get(action,[]):
                if corrections>=1:
                    raise RuntimeError('Repeated invalid tool target')
                corrections+=1
                messages.append({'role':'user','content':[{'type':'input_text','text':
                    'Invalid tool call. Select exactly one legal target: '+json.dumps(legal)}]})
                continue
            append_json(memory.root/'decisions.jsonl',{'step':step,'decision':decision})
            if action!='inspect':
                return decision
            inspections+=1
            record,images=memory.inspect(target)
            paths.extend(images)
            content=[{'type':'input_text','text':json.dumps({'inspected_node':record,
                'remaining_inspections':2-inspections},default=lambda v:np.asarray(v).tolist())}]
            content.extend(image_content(image) for image in images)
            messages.append({'role':'user','content':content})

    @torch.no_grad()
    def gpt_rollout(self):
        self.envs.resume_all()
        observations=self.envs.reset()
        episode=self.envs.current_episodes()[0]
        episode_id=str(episode.episode_id)
        memory=Memory(self.output/'episodes'/episode_id)
        graph=BoundGraphMap(False,self.config.IL.loc_noise,self.config.MODEL.merge_ghost,0)
        self.gmaps=[graph]
        previous=None
        feedback=None
        failed=None
        for step in range(self.max_len):
            raw=observations[0]
            observations=extract_instruction_tokens(observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                max_length=self.config.IL.max_text_len,pad_id=1,task_type=1)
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
            reason='gpt'
            if step==self.max_len-1 or not graph.ghost_pos:
                decision={'action':'stop','node_id':node}
                reason='navigation_budget' if step==self.max_len-1 else 'no_frontier'
            else:
                try:
                    decision=self.choose(episode_id,step,memory,snapshot,panorama)
                except ModelRoutingError:
                    raise
                except Exception as error:
                    failed=str(error)
                    write_json(memory.root/'failure.json',{'error':failed,'step':step})
                    decision={'action':'stop','node_id':node}
                    reason='api_or_decision_failure'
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
                previous=front
                if self.config.MODEL.consume_ghost:
                    graph.delete_ghost(target)
                    memory.records[target]['active_for_move']=False
            write_json(memory.root/('step_%02d.json'%step),{'snapshot':snapshot,'decision':decision,
                                                        'reason':reason,'action':action})
            outputs=self.envs.step([{'action':action,'vis_info':None}])
            observation,_,done,info=outputs[0]
            feedback=self.envs.call_at(0,'get_feedback')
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
                self.pbar.update()
                self.envs.pause_at(0)
                return
            observations=[observation]
        raise RuntimeError('Episode did not terminate at budget')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['baseline','gpt'],required=True)
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--subset',default='gpt_vln/subset20.json')
    parser.add_argument('--model',default='gpt-6.2-sol')
    parser.add_argument('--api-file',default='api.txt')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    if (output/'episode_results.json').exists():
        raise RuntimeError('Output already contains results; select a fresh output directory')
    subset=json.loads(Path(args.subset).read_text())
    ids=[item['episode_id'] for item in subset['episodes']]
    checkpoint='data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth'
    config=get_config('run_r2r/iter_train.yaml')
    config.defrost()
    config.SIMULATOR_GPU_IDS=[args.gpu]; config.TORCH_GPU_IDS=[args.gpu]; config.TORCH_GPU_ID=args.gpu
    config.GPU_NUMBERS=1; config.NUM_ENVIRONMENTS=1; config.local_rank=0
    config.ENV_NAME='LoggedR1Env'; config.EVAL.EPISODE_ID=ids; config.EVAL.EPISODE_COUNT=len(ids)
    config.EVAL.SPLIT='val_unseen'; config.EVAL.CKPT_PATH_DIR=checkpoint
    config.IL.back_algo='control'
    config.MODEL.pretrained_path='pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt'
    config.RESULTS_DIR=str(output); config.TENSORBOARD_DIR=str(output/'tensorboard')
    config.CHECKPOINT_FOLDER=str(output/'checkpoints')
    config.freeze()
    write_json(output/'manifest.json',{'subset':subset,'mode':args.mode,'model':args.model if args.mode=='gpt' else None,
                                      'checkpoint':checkpoint,'harness_version':'v0.1','parallelism':'1 GPU, 1 environment'})
    (output/'config.yaml').write_text(config.dump())
    seed=config.TASK_CONFIG.SEED
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=False
    torch.set_num_threads(1); torch.cuda.set_device(args.gpu)
    started=time.monotonic()
    prepare_clip(checkpoint)
    trainer=ComparisonTrainer(config,args)
    try:
        trainer.eval()
    finally:
        if hasattr(trainer,'envs'):
            trainer.envs.close()
    total=time.monotonic()-started
    records=trainer.episode_records
    assert set(records)==set(ids),(set(ids)-set(records))
    metrics={key:float(np.mean([row['metrics'][key] for row in records.values()]))
             for key in next(iter(records.values()))['metrics']}
    failures=[key for key in ids if (output/'episodes'/key/'failure.json').exists()]
    summary={'episodes':len(records),'failed_episode_ids':failures,'metrics':metrics,
        'total_wall_seconds':total,'episode_wall_seconds':sum(row['episode_wall_seconds'] for row in records.values()),
        'usage':trainer.planner.stats if trainer.planner else {'requests':0,'total_tokens':0}}
    write_json(output/'summary.json',summary)
    print('RUN_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
