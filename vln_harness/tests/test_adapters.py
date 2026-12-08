"""Native VLN compatibility tests; no GPU, model inference or external API."""
import copy,json,math,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
# Preserve the established native-library import order.
import gpt_vln.runner
from vln_harness.control import execute_route
from vln_harness.environment import ValidatedVLNEnv, NativePrimitives
from vln_harness.protocol import build_config, select_episodes, validate_subset, aggregate_results, config_signature
from harness_config import load_config
from experience import FeaturePlanner, ExperienceStore
from planner import Planner, OperationalError
from habitat.sims.habitat_simulator.actions import HabitatSimActions as Actions


class NativeSim:
    def __init__(self,turn=15,blocked=False):
        self.pos=np.zeros(3);self.angle=0.;self.previous_step_collided=False;self.blocked=blocked
        self.agent=NS(agent_config=NS(action_space={
            Actions.TURN_LEFT:NS(actuation=NS(amount=turn)),
            Actions.TURN_RIGHT:NS(actuation=NS(amount=turn)),
            Actions.MOVE_FORWARD:NS(actuation=NS(amount=.25))}))
    def get_agent(self,index):return self.agent
    def get_agent_state(self):return NS(position=self.pos.copy(),rotation=np.quaternion(math.cos(self.angle/2),0,math.sin(self.angle/2),0))
    def step_without_obs(self,action):
        self.previous_step_collided=False
        if action==Actions.TURN_LEFT:self.angle+=math.radians(self.agent.agent_config.action_space[action].actuation.amount)
        elif action==Actions.TURN_RIGHT:self.angle-=math.radians(self.agent.agent_config.action_space[action].actuation.amount)
        elif self.blocked:self.previous_step_collided=True
        else:self.pos+=np.array([-math.sin(self.angle)*.25,0,-math.cos(self.angle)*.25])


def environment(root,turn=15,blocked=False,budget=5000):
    env=ValidatedVLNEnv.__new__(ValidatedVLNEnv)
    sim=NativeSim(turn,blocked)
    native=NS(sim=sim,episode_over=False,current_episode=NS(episode_id='1'),
              _task=NS(measurements=NS(update_measures=lambda **kw:None)))
    native.task=native._task
    def stop(action):
        assert action==Actions.STOP
        native.episode_over=True
        return {'native_stop':True}
    native.step=stop
    env._env=native;env.low_steps=0;env.traveled=0.;env.collisions=0
    env.trajectory=[[0.,0.,0.]];env.episode_dir=root;env.video_option=[]
    env.harness_config=dict(load_config(),movement_validation=True);env.primitive_budget=budget
    env.get_observation_at=lambda pos,rotation:{'current_pose':pos.tolist()}
    env.get_info=lambda obs:{'scoring_only_secret':'must_not_enter_receipt'}
    env.get_reward=lambda obs:0.
    return env


def move(destination=(0,0,-1),back_path=(),front='0',front_pos=(0,0,0)):
    return {'act':4,'cur_vp':'0','front_vp':front,'front_pos':np.array(front_pos),
            'ghost_vp':'g0','ghost_pos':np.array(destination),'back_path':list(back_path),'tryout':True}


class Adapters(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()

    def test_native_turn_amounts_are_preserved(self):
        for turn,expected in [(15,2),(30,1)]:
            folder=self.root/str(turn);folder.mkdir();env=environment(folder,turn=turn)
            env.step(move((-.5,0,-math.sqrt(3)/2)))
            actions=[json.loads(line)['action'] for line in (folder/'low_level.jsonl').read_text().splitlines()]
            self.assertEqual(actions.count(Actions.TURN_LEFT),expected)
            self.assertEqual(env.feedback['execution_status'],'reached')
            self.assertGreater(env.traveled,0)

    def test_native_blocked_route_aborts_before_ghost_or_stop(self):
        env=environment(self.root,blocked=True)
        result=env.step(move((0,0,-3),[('corner',[0,0,-2])],'corner',(0,0,-2)))
        self.assertFalse(result[2]);self.assertEqual(env.low_steps,3)
        self.assertEqual(env.feedback['graph_predecessor'],'0')
        self.assertEqual(len(env.feedback['legs']),1)
        self.assertNotIn('scoring_only_secret',json.dumps(env.feedback))
        action={'act':0,'cur_vp':'0','stop_vp':'corner','stop_pos':np.array([0,0,-2]),
                'back_path':[('corner',np.array([0,0,-2]))],'tryout':True}
        env.step(action)
        self.assertFalse(env.feedback['subtask_stop_declared']);self.assertFalse(env._env.episode_over)

    def test_native_stop_and_budget(self):
        env=environment(self.root)
        action={'act':0,'cur_vp':'0','stop_vp':'0','stop_pos':np.zeros(3),'back_path':[],'tryout':True}
        observations,_,done,_=env.step(action)
        self.assertTrue(done);self.assertEqual(observations,{'native_stop':True})
        self.assertEqual(env.low_steps,1);self.assertTrue(env.feedback['subtask_stop_declared'])
        other=self.root/'budget';other.mkdir();env=environment(other,budget=1)
        _,_,done,_=env.step(move((0,0,-2)))
        self.assertTrue(done);self.assertEqual(env.feedback['execution_status'],'partial')
        self.assertFalse(env.feedback['subtask_stop_declared'])

    def test_route_rejects_teleport_or_inconsistent_destination(self):
        env=environment(self.root);action=move();action['back_path']=None
        with self.assertRaises(ValueError):execute_route(NativePrimitives(env),action,env.harness_config)
        action=move(front='missing')
        with self.assertRaises(ValueError):execute_route(NativePrimitives(env),action,env.harness_config)
        self.assertEqual(env.low_steps,0)

    def test_independent_switches_and_native_configs(self):
        for benchmark in ('r2r','rxr'):
            for movement in (False,True):
                for experience in ('off','on_demand'):
                    args=NS(benchmark=benchmark,gpu=0,languages=None,
                            features=dict(load_config(),movement_validation=movement,experience_mode=experience))
                    config,checkpoint=build_config(args,self.root)
                    self.assertEqual(config.ENV_NAME,'ValidatedVLNEnv' if movement else 'LoggedR1Env')
                    self.assertEqual(config.MODEL.task_type,benchmark)
                    self.assertEqual(config.TASK_CONFIG.SIMULATOR.TURN_ANGLE,15 if benchmark=='r2r' else 30)
                    self.assertEqual(config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV,90 if benchmark=='r2r' else 63)
                    self.assertEqual(config.TASK_CONFIG.TASK.SUCCESS.SUCCESS_DISTANCE,3)
                    if benchmark=='rxr':self.assertEqual(config.IL.RECOLLECT_TRAINER.gt_file,config.TASK_CONFIG.TASK.NDTW.GT_PATH)

    def test_resume_signature_allows_gpu_change_but_not_task_change(self):
        args=NS(benchmark='r2r',gpu=0,languages=None,features=load_config())
        first,_=build_config(args,self.root)
        args.gpu=4;second,_=build_config(args,self.root)
        self.assertEqual(config_signature(first),config_signature(second))
        args.features['movement_validation']=True;third,_=build_config(args,self.root)
        self.assertNotEqual(config_signature(first),config_signature(third))

    def test_subset_membership_and_uniqueness(self):
        episodes={'1':{},'2':{}}
        file=self.root/'ids.json';file.write_text('["2","1"]')
        self.assertEqual(validate_subset(file,episodes),['2','1'])
        file.write_text('["1","1"]')
        with self.assertRaises(ValueError):validate_subset(file,episodes)
        file.write_text('["3"]')
        with self.assertRaises(ValueError):validate_subset(file,episodes)

    def test_rxr_language_filter_is_explicit(self):
        import gzip
        path=self.root/'data.json.gz'
        with gzip.open(str(path),'wt') as out:
            json.dump({'episodes':[{'episode_id':1,'instruction':{'language':'en-US'}},
                                   {'episode_id':2,'instruction':{'language':'hi-IN'}}]},out)
        config=NS(EVAL=NS(LANGUAGES=['*']),TASK_CONFIG=NS(DATASET=NS(DATA_PATH=str(path))))
        self.assertEqual(len(select_episodes(config,'rxr')[0]),2)
        self.assertEqual(list(select_episodes(config,'rxr',['en-US'])[0]),['1'])
        with self.assertRaises(ValueError):select_episodes(config,'rxr',['unknown'])

    def test_vln_prompts_are_not_objectnav_or_lhpr(self):
        import planner as transport
        (self.root/'api.txt').write_text('base_url="https://example.invalid/v1"\n'+'sk-'+'unit_test')
        for benchmark in ('r2r','rxr'):
            with patch.object(transport,'PROJECT',self.root):
                planner=FeaturePlanner(benchmark,self.root,load_config())
            self.assertNotIn('ObjectNav',planner.instructions)
            self.assertNotIn('multiple ordered navigation stages',planner.instructions)
            self.assertIn("complete navigation instruction",planner.instructions)
            planner.close()

    def test_vln_rollout_consumes_receipt_and_preserves_frontier(self):
        import vln_harness.runner as runner
        folder=self.root/'episodes/1';folder.mkdir(parents=True)
        native=environment(folder,blocked=True)
        rgb={('rgb' if i==0 else 'rgb_'+str(i*30)):np.zeros((224,224,3),dtype=np.uint8) for i in range(12)}
        native.get_observation_at=lambda *a:dict(rgb)
        native.get_info=lambda obs:{'position':{'position':native.trajectory,'distance':[4.]*len(native.trajectory)},
                                   'steps_taken':native.low_steps,'collisions':{'count':native.collisions}}
        class Vector:
            def resume_all(self):pass
            def reset(self):return [dict(rgb)]
            def current_episodes(self):return [NS(episode_id='1',instruction=NS(instruction_text='Walk to the door.'))]
            def step(self,actions):return [native.step(**actions[0])]
            def call_at(self,index,method):return native.get_feedback()
            def pause_at(self,index):self.paused=True
        class FakePlanner:
            def __init__(self,benchmark,root,config):
                self.mode=config['experience_mode'];self.experience=ExperienceStore(root,None)
                self.usage={'requests':0};self.snapshots=[]
            def decide(self,step,messages):
                self.usage['requests']+=1
                self.snapshots.append(json.loads(messages[0]['content'][0]['text']))
                return {'action':'move','node_id':'g0'}
        def net(mode,**kwargs):
            if mode=='waypoint':return {'cand_angles':[[0.]],'cand_distances':[[1.]],'cand_img_idxes':[[0]]}
            return torch.ones((1,1,1)),torch.ones((1,1))
        trainer=runner.ComparisonTrainer.__new__(runner.ComparisonTrainer)
        trainer.output=self.root;trainer.envs=Vector();trainer.device=torch.device('cpu');trainer.obs_transforms=[]
        trainer.config=NS(IL=NS(loc_noise=.5,max_text_len=128,tryout=True),MODEL=NS(merge_ghost=True,consume_ghost=True),
            TASK_CONFIG=NS(TASK=NS(INSTRUCTION_SENSOR_UUID='instruction'),SIMULATOR=NS(RGB_SENSOR=NS(HFOV=90),HABITAT_SIM_V0=NS(ALLOW_SLIDING=True))))
        trainer.args=NS(benchmark='r2r',features=dict(load_config(),movement_validation=True))
        trainer.policy=NS(net=net);trainer.waypoint_predictor=None;trainer.max_len=2;trainer.stat_eps={};trainer.pbar=None
        trainer.gt_data={'1':{'locations':[[0.,0.,0.],[0.,0.,-3.]]}}
        trainer.get_pos_ori=lambda:([native._env.sim.pos.copy()],[NativePrimitives(native).orientation()])
        trainer._vp_feature_variable=lambda wp:{'nav_types':torch.tensor([[1]])}
        with patch.object(runner,'FeaturePlanner',FakePlanner),patch.object(runner,'batch_obs',lambda *a:{}),patch.object(runner,'apply_obs_transforms_batch',lambda b,t:b):
            trainer.gpt_rollout()
        self.assertEqual(len(trainer.gmaps[0].node_pos),1)
        self.assertIn('g0',trainer.gmaps[0].ghost_pos)
        self.assertEqual(trainer.planner.usage['requests'],1)
        history=json.loads((folder/'execution_history.json').read_text())
        self.assertEqual(history[0]['execution_status'],'blocked')
        self.assertTrue(history[1]['subtask_stop_declared'])
        self.assertEqual(trainer.stat_eps['1']['success'],0.)
        self.assertTrue(trainer.envs.paused)

    def test_usage_includes_archived_attempts(self):
        episode=self.root/'episodes/1';episode.mkdir(parents=True)
        (episode/'result.json').write_text(json.dumps({'episode_id':'1','metrics':{'success':1.},'episode_wall_seconds':2.,'experience_usage':{'queries':1}}))
        (episode/'usage.json').write_text('{"requests":2,"total_tokens":200}')
        old=self.root/'incomplete_attempts/one/episodes/1';old.mkdir(parents=True)
        (old/'usage.json').write_text('{"requests":1,"total_tokens":100}')
        result=aggregate_results(self.root,['1','2'])
        self.assertEqual(result['completed'],1);self.assertFalse(result['complete'])
        self.assertEqual(result['actual_usage']['total_tokens'],300)
        self.assertEqual(result['experience_usage']['queries'],1)


if __name__=='__main__':unittest.main()
