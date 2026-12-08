"""CPU regressions: physical receipts, bounded retrieval, and resume isolation."""
import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from movement import move_checked, execute_checked, FailedMoves
from graph import BoundGraphMap, ValidatedGraphMap
from experience import ExperienceStore, FeaturePlanner, RECALL_SCHEMA, valid_recall
from planner import Planner, SCHEMA, OperationalError
from harness_config import load_config, freeze_protocol
from run_benchmark import choose, run_case


class Sim:
    def __init__(self, blocked=False, budget=100):
        self.pos = np.zeros(3); self.angle = 0.; self.steps = 0; self.distance = 0.
        self.blocked = blocked; self.budget = budget; self.done = False; self.stops = 0
        self.stage = 0; self.actions = []
    def position(self): return self.pos.copy()
    def orientation(self): return np.array([0, math.sin(self.angle/2), 0, math.cos(self.angle/2)])
    def primitive(self, action):
        if self.steps >= self.budget or self.done: return False
        self.steps += 1; self.actions.append(action)
        if action == 'turn_left': self.angle += math.pi/6
        elif action == 'turn_right': self.angle -= math.pi/6
        elif not self.blocked:
            self.pos += np.array([-math.sin(self.angle)*.25, 0, -math.cos(self.angle)*.25]); self.distance += .25
        return True
    def stop_stage(self):
        if self.steps >= self.budget: return False
        self.steps += 1; self.stops += 1; self.stage += 1; self.done = True; return True


class Library:
    def __init__(self): self.calls = []
    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return [{'id':'train_only', 'condition':'visible door', 'action':'check doorway', 'caveat':'not a goal', 'theme':'door'}]


def add(graph, prev, name, point, targets=()):
    graph.update_graph(prev, 1, name, np.array(point, dtype=float), np.zeros(1),
                       ['candidate']*len(targets), [np.array(t, dtype=float) for t in targets],
                       [np.zeros(1)]*len(targets), None)


class Features(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.config = dict(load_config(), movement_validation=True)
    def tearDown(self): self.temp.cleanup()

    def test_reached_and_blocked(self):
        sim = Sim(); r = move_checked(sim, [0,0,-1], self.config)
        self.assertEqual(r['status'], 'reached'); self.assertLessEqual(r['target_residual_m'], .35)
        sim = Sim(blocked=True); r = move_checked(sim, [0,0,-3], self.config)
        self.assertEqual(r['status'], 'blocked'); self.assertEqual(sim.steps, 3)
        self.assertEqual(r['traveled_distance_m'], 0)

    def test_budget_and_bad_telemetry(self):
        r = move_checked(Sim(budget=1), [0,0,-2], self.config)
        self.assertEqual(r['status'], 'partial'); self.assertEqual(r['reason'], 'primitive_budget_exhausted')
        with self.assertRaises(ValueError): move_checked(Sim(), [float('nan'),0,0], self.config)
        sim = Sim(); sim.pos[0] = float('nan')
        with self.assertRaises(ValueError): move_checked(sim, [0,0,-1], self.config)

    def test_route_abort_does_not_remove_frontier_or_stop(self):
        g = BoundGraphMap(False,.5,True,0)
        add(g,None,'a',[0,0,0]); add(g,'a','b',[0,0,-2], [[0,0,-3]])
        sim = Sim(blocked=True)
        r = execute_checked(sim,g,'a',{'action':'move','node_id':'g0'},self.config)
        self.assertEqual(len(r['legs']),1); self.assertEqual(r['graph_predecessor'],'a')
        self.assertIn('g0',g.ghost_pos); self.assertEqual(sim.steps,3)
        sim = Sim(blocked=True)
        r = execute_checked(sim,g,'a',{'action':'stop','node_id':'b'},self.config)
        self.assertFalse(r['subtask_stop_declared']); self.assertEqual(sim.stops,0)
        self.assertEqual(r['graph_predecessor'],'a')

    def test_success_deletes_ghost_and_stop_requires_budget(self):
        g = BoundGraphMap(False,.5,True,0); add(g,None,'a',[0,0,0],[[0,0,-1]])
        r=execute_checked(Sim(),g,'a',{'action':'move','node_id':'g0'},self.config)
        self.assertEqual(r['execution_status'],'reached'); self.assertNotIn('g0',g.ghost_pos)
        r=execute_checked(Sim(budget=0),g,'a',{'action':'stop','node_id':'a'},self.config)
        self.assertFalse(r['subtask_stop_declared']); self.assertEqual(r['execution_status'],'partial')

    def test_revisit_dedup_and_failure_quarantine(self):
        g=ValidatedGraphMap(False,.5,True,0); add(g,None,'0',[0,0,0],[[0,0,-1]])
        node,_,_=g.identify_node(np.zeros(3),np.array([0,0,0,1]),[],[])
        self.assertEqual(node,'0'); add(g,'0',node,[0,0,0]); self.assertEqual(len(g.node_pos),1)
        self.assertFalse(g.graph_nx.has_edge('0','0'))
        failures=FailedMoves(); r=execute_checked(Sim(blocked=True),g,'0',{'action':'move','node_id':'g0'},self.config)
        failures.record(r,0); g.ghost_aug_pos={'regenerated':np.array([0,0,-1.1])}
        self.assertEqual(failures.suppressed(g,np.zeros(3),1),['regenerated'])
        self.assertEqual(failures.suppressed(g,np.zeros(3),4),[])
        failures.record(r,4)
        self.assertEqual(failures.suppressed(g,np.zeros(3),99),['regenerated'])
        self.assertEqual(failures.suppressed(g,np.array([2,0,0]),99),[])

    def test_scopes_no_gt_leak_and_cache(self):
        library=Library(); store=ExperienceStore(self.root,library)
        self.assertEqual(library.calls,[])
        store.record({'action':'move','target_node_id':'g1','execution_status':'blocked',
                      'distance_to_goal':.1,'success':True,'goal_position':[1,2,3]},0)
        req={'scope':'episode_memory','query':'blocked','limit':3}
        result=store.query(req,1); text=json.dumps(result)
        self.assertNotIn('distance_to_goal',text); self.assertNotIn('goal_position',text)
        self.assertEqual(result['records'][0]['task_success'],'unknown'); self.assertEqual(library.calls,[])
        req={'scope':'training_prior','query':'door','limit':3}
        store.query(req,1); store.query(req,2)
        self.assertEqual(len(library.calls),1); self.assertEqual(store.stats['cache_hits'],1)
        other=ExperienceStore(self.root/'other',library)
        self.assertEqual(other.query({'scope':'episode_memory','query':'blocked','limit':3},0)['records'],[])
        self.assertLessEqual(sum(len(json.dumps(r)) for r in result['records']),4200)

    def test_recall_bounds_and_schema(self):
        d={'action':'recall','node_id':'','memory_request':{'scope':'episode_memory','query':'blocked','limit':1}}
        self.assertTrue(valid_recall(d))
        for limit in [0,4,True]:
            d['memory_request']['limit']=limit; self.assertFalse(valid_recall(d))
        self.assertNotIn('recall',SCHEMA['properties']['action']['enum'])
        self.assertIn('recall',RECALL_SCHEMA['properties']['action']['enum'])

    def test_choose_recall_then_move_and_enforce_call_limit(self):
        class FakePlanner:
            mode='on_demand'
            def __init__(self,root,decisions):
                self.experience=ExperienceStore(root,Library()); self.decisions=iter(decisions); self.inputs=[]
            def decide(self,step,messages):
                self.inputs.append(copy.deepcopy(messages)); return next(self.decisions)
        class Memory:
            root=self.root
        panorama=self.root/'image.jpg'; panorama.write_bytes(b'fake')
        snapshot={'instruction':'Find a chair.','legal_move_ids':['g0'],'legal_stop_ids':['0'],'legal_inspect_ids':[]}
        recall={'action':'recall','node_id':'','memory_request':{'scope':'training_prior','query':'visible door','limit':1}}
        move={'action':'move','node_id':'g0','memory_request':None}
        planner=FakePlanner(self.root,[recall,move,move])
        self.assertEqual(choose(planner,Memory(),snapshot,panorama,0),move)
        self.assertEqual(planner.experience.stats['queries'],1)
        self.assertIn('train_only',json.dumps(planner.inputs[1]))
        choose(planner,Memory(),snapshot,panorama,1)
        self.assertNotIn('train_only',json.dumps(planner.inputs[2]))
        planner=FakePlanner(self.root,[recall]*4)
        with self.assertRaises(OperationalError): choose(planner,Memory(),snapshot,panorama,2)
        self.assertEqual(planner.experience.stats['queries'],2)

    def test_manifest_rejects_mixed_resume_and_historical_results(self):
        subset=self.root/'subset.json'; subset.write_text('{"cases":[]}')
        root=self.root/'run'; root.mkdir()
        freeze_protocol(root,'ovon',self.config,subset)
        freeze_protocol(root,'ovon',self.config,subset)
        with self.assertRaises(ValueError): freeze_protocol(root,'ovon',dict(self.config,arrival_tolerance_m=.2),subset)
        subset.write_text('{"cases":[1]}')
        with self.assertRaises(ValueError): freeze_protocol(root,'ovon',self.config,subset)
        old=self.root/'old'; (old/'episodes'/'one').mkdir(parents=True)
        (old/'episodes/one/result.json').write_text('{}')
        with self.assertRaises(ValueError): freeze_protocol(old,'ovon',self.config,subset)

    def test_runner_records_failed_move_then_stops_at_reused_node(self):
        import run_benchmark as runner
        class FakeSim(Sim):
            instruction = 'Find a chair.'
            def __init__(self,*args): super().__init__(blocked=True)
            def observe(self): return np.zeros((12,224,224,3),dtype=np.uint8), np.zeros((12,256,256,1))
            def results(self): return {'success':0.0}
            def close(self): pass
        class FakePlanner:
            mode='on_demand'
            def __init__(self,b,root,config):
                self.experience=ExperienceStore(root,Library()); self.usage={'requests':0}; self.index=0
            def decide(self,step,messages):
                self.usage['requests']+=1
                self.index+=1
                return {'action':'move' if self.index==1 else 'stop','node_id':'g0' if self.index==1 else '0','memory_request':None}
            def close(self): pass
        class Backend:
            def predict(self,rgb,depth): return {'elapsed_seconds':0.,'angles':[0.],'distances':[1.],'view_indices':[0]}
        config=dict(self.config,experience_mode='on_demand')
        root=self.root/'run/episodes/case'
        with patch.object(runner,'BenchmarkSimulator',FakeSim), patch.object(runner,'FeaturePlanner',FakePlanner), patch.object(runner,'BASE',self.root):
            result=run_case('ovon',{'case_id':'case'},root,Backend(),config)
        self.assertEqual(result['high_level_decisions'],2)
        receipts=[json.loads(line) for line in (root/'movement_receipts.jsonl').read_text().splitlines()]
        self.assertEqual(receipts[0]['execution_status'],'blocked')
        self.assertTrue(receipts[1]['subtask_stop_declared'])
        context=json.loads((root/'context_001_0_0_0.json').read_text())['snapshot']
        self.assertEqual(len(context['visited_nodes']),1)
        self.assertEqual(context['legal_move_ids'],[])
        self.assertEqual(result['experience_usage']['queries'],0)
        self.assertEqual(len((root/'episode_execution_memory.jsonl').read_text().splitlines()),2)

    def test_extended_schema_and_recall_usage_via_mock_transport(self):
        import planner as transport
        from unittest.mock import Mock
        (self.root/'api.txt').write_text('base_url="https://example.invalid/v1"\n'+'sk-'+'unit_test_only')
        recall={'action':'recall','node_id':'','memory_request':{'scope':'training_prior','query':'door','limit':1}}
        move={'action':'move','node_id':'g0','memory_request':None}
        def response(decision):
            value=Mock(); value.ok=True; value.status_code=200
            value.json.return_value={'model':'gpt-6.2-sol','status':'completed',
                'usage':{'input_tokens':100,'output_tokens':10,'total_tokens':110},
                'output':[{'content':[{'type':'output_text','text':json.dumps(decision)}]}]}
            return value
        session=Mock(); session.post.side_effect=[response(recall),response(move)]
        config=dict(load_config(),experience_mode='on_demand')
        with patch.object(transport,'PROJECT',self.root), patch.object(transport.requests,'Session',return_value=session):
            planner=FeaturePlanner('ovon',self.root,config,Library())
        panorama=self.root/'image.jpg'; panorama.write_bytes(b'fake')
        memory=Mock(); memory.root=self.root
        snapshot={'instruction':'Find a chair.','legal_move_ids':['g0'],'legal_stop_ids':['0'],'legal_inspect_ids':[]}
        self.assertEqual(choose(planner,memory,snapshot,panorama,0),move)
        self.assertEqual(planner.usage['requests'],2)
        self.assertEqual(planner.usage['total_tokens'],220)
        self.assertEqual(session.post.call_args_list[0][1]['json']['text']['format']['schema'],RECALL_SCHEMA)
        self.assertEqual(planner.experience.stats['queries'],1)
        planner.close()

    def test_planner_modes_without_api(self):
        def initialize(planner,benchmark,output):
            planner.output=Path(output); planner.instructions='original'
        def capture(planner,step,messages): return messages
        library=Library()
        with patch.object(Planner,'__init__',initialize), patch.object(Planner,'decide',capture):
            off=FeaturePlanner('ovon',self.root,load_config(),library)
            messages=[{'role':'user','content':[{'type':'input_text','text':json.dumps({'instruction':'Find a door.'})}]}]
            self.assertEqual(off.decide(0,messages),messages); self.assertEqual(library.calls,[])
            config=dict(load_config(),experience_mode='on_demand')
            demand=FeaturePlanner('ovon',self.root,config,library)
            self.assertEqual(demand.decide(0,messages),messages); self.assertEqual(library.calls,[])
            config['experience_mode']='legacy'; legacy=FeaturePlanner('ovon',self.root,config,library)
            self.assertIn('train_only',json.dumps(legacy.decide(0,messages)))
            legacy.decide(1,messages); self.assertEqual(len(library.calls),1)
            self.assertEqual(len(messages[0]['content']),1)


if __name__=='__main__': unittest.main()
