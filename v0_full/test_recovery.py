"""No API calls: verify same-step retries, permanent errors, accepted failures, dedup and unknown usage."""
import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from . import common,worker

class RecoveryTests(unittest.TestCase):
 def test_same_step_transient_retry(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);p=worker.ResilientPlanner.__new__(worker.ResilientPlanner);p.output=root;p.stats={'requests':1}
   common.write(root/'episodes/9/api/00001.json',{'http_status':503})
   messages=[{'role':'user','content':[]}];decision={'action':'move','node_id':'g0'}
   with patch.object(worker,'ROOT',root),patch.object(worker.time,'sleep'),patch.object(worker.Planner,'decide',side_effect=[RuntimeError('temporary'),decision]) as f:
    self.assertEqual(p.decide('9',3,messages),decision)
    self.assertEqual(f.call_args_list[0],f.call_args_list[1]);self.assertIs(f.call_args_list[1][0][2],messages)
 def test_permanent_error_pauses(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);p=worker.ResilientPlanner.__new__(worker.ResilientPlanner);p.output=root;p.stats={'requests':1}
   common.write(root/'episodes/9/api/00001.json',{'http_status':401})
   with patch.object(worker.Planner,'decide',side_effect=RuntimeError('auth')):
    with self.assertRaises(worker.InfrastructurePause):p.decide('9',3,[])
 def test_navigation_failure_kept_and_incomplete_excluded(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);common.write(root/'plan.json',{'historical_root':'historical'});common.write(root/'reused/episode_results.json',{'1':{'episode_id':'1'}})
   a=root/'attempts/batch01/worker0/episodes/2';common.write(a/'result.json',{'episode_id':'2','metrics':{'success':0}});common.write(a/'status.json',{'status':'completed'})
   incomplete=root/'attempts/batch02/worker0/episodes/3';common.write(incomplete/'result.json',{'episode_id':'3'})
   records,_=common.accepted(root);self.assertEqual(set(records),{'1','2'});self.assertEqual(records['2']['metrics']['success'],0)
   common.write(incomplete/'status.json',{'status':'failed'});self.assertEqual(set(common.accepted(root)[0]),{'1','2'})
   duplicate=root/'attempts/batch03/worker0/episodes/2';common.write(duplicate/'result.json',{'episode_id':'2'});common.write(duplicate/'status.json',{'status':'completed'})
   with self.assertRaises(RuntimeError):common.accepted(root)
 def test_final_usage_includes_abandoned_and_unknown_requests(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);old={'episode_id':'1','metrics':{'success':1},'usage':{},'episode_wall_seconds':0}
   common.write(root/'plan.json',{'historical_root':'historical','episodes':[{'episode_id':'1'},{'episode_id':'2'}]})
   common.write(root/'reused/episode_results.json',{'1':old});common.write(root/'reused/summary.json',{'usage':{}})
   w=root/'attempts/batch01/worker0';ep=w/'episodes/2'
   common.write(ep/'result.json',{'episode_id':'2','metrics':{'success':0},'usage':{'requests':1,'total_tokens':17},'episode_wall_seconds':1});common.write(ep/'status.json',{'status':'completed'})
   common.write(ep/'api/00001.json',{'response':{'usage':{'total_tokens':17,'input_tokens':12,'output_tokens':5}},'elapsed_seconds':1})
   abandoned=w/'episodes/3';common.write(abandoned/'api/00002.json',{'response':{'usage':{'total_tokens':9,'input_tokens':7,'output_tokens':2}},'elapsed_seconds':1})
   (abandoned/'request_journal.jsonl').write_text('{"request_id":2}\n{"request_id":3}\n')
   common.write(w/'api_usage.json',{'total_tokens':0}) # Deliberately stale checkpoint.
   result=common.aggregate(root)
   self.assertEqual(result['new_actual_usage']['total_tokens'],26)
   self.assertEqual(result['new_actual_usage']['requests'],3)
   self.assertEqual(result['requests_without_finished_local_record'],1)
   self.assertEqual(result['unfinished_or_abandoned_attempt_usage']['total_tokens'],9)
   self.assertTrue(result['complete'])
 def test_classification(self):
  for status in [None,408,429,500,502,503,504]:self.assertEqual(common.classify({'http_status':status}),'transient')
  for status in [200,400,401,403,404,422]:self.assertEqual(common.classify({'http_status':status}),'permanent')
if __name__=='__main__':unittest.main()
