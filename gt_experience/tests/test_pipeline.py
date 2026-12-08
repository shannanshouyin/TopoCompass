import copy,json,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from gt_experience import build,campaign
from gt_experience.common import write,sha
from gt_experience.retrieval import Library

class PipelineTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
  self.demos=[{'source_id':'r2r/train/1','instruction':'Walk past the sofa and turn left at the stairs.'}]
  self.answer={'entries':[{'source_id':'r2r/train/1','rules':[{'condition':'When the instruction locates a turn at a staircase.','action':'Identify the specified staircase before making the turn.','caveat':'Do not treat every staircase as the intended one.','instruction_quote':'turn left at the stairs','theme':'turns'}]}]}
 def tearDown(self):self.temp.cleanup()
 def test_exact_training_provenance(self):
  build.validate(self.answer,self.demos)
  for mutation in ['source','quote','identifier']:
   bad=copy.deepcopy(self.answer)
   if mutation=='source':bad['entries'][0]['source_id']='r2r/val_unseen/1'
   if mutation=='quote':bad['entries'][0]['rules'][0]['instruction_quote']='imaginary kitchen'
   if mutation=='identifier':bad['entries'][0]['rules'][0]['action']='Always move to node_12 now.'
   with self.assertRaises(ValueError):build.validate(bad,self.demos)
  duplicate=copy.deepcopy(self.answer);duplicate['entries']*=2
  with self.assertRaises(ValueError):build.validate(duplicate,self.demos)
 def make_library(self):
  db=sqlite3.connect(str(self.root/'experience.sqlite'));db.execute('CREATE TABLE rules(id TEXT PRIMARY KEY,payload TEXT)');db.execute('CREATE VIRTUAL TABLE search USING fts5(id UNINDEXED,text)')
  for i,text,route in [('a','sofa stairs turn left','r1'),('b','sofa stairs turn left duplicate','r1'),('c','bedroom dresser bed','r2')]:
   rule={'id':i,'condition':text,'action':'Check present visual evidence first.','caveat':'Do not infer goal arrival from the rule.','theme':'turns','evidence':[{'route_key':route}]};db.execute('INSERT INTO rules VALUES (?,?)',(i,json.dumps(rule)));db.execute('INSERT INTO search VALUES (?,?)',(i,text))
  db.commit();db.close();write(self.root/'manifest.json',{'status':'frozen','source_split':'train','language':'English','episodes':30815,'sqlite_sha256':sha(self.root/'experience.sqlite')})
 def test_retrieval_diversity_and_no_source_payload(self):
  self.make_library();lib=Library(self.root);rules=lib.search('Walk past the sofa and turn left at the stairs.')
  self.assertEqual(len(rules),1);self.assertIn(rules[0]['id'],['a','b']);self.assertNotIn('evidence',rules[0]);self.assertEqual(lib.search('the and you'),[])
 def test_partial_or_changed_library_rejected(self):
  self.make_library();m=json.loads((self.root/'manifest.json').read_text());m['episodes']=15;write(self.root/'manifest.json',m)
  with self.assertRaises(ValueError):Library(self.root)
  m['episodes']=30815;m['sqlite_sha256']='incorrect';write(self.root/'manifest.json',m)
  with self.assertRaises(ValueError):Library(self.root)
 def test_completed_failure_kept_not_retried_and_usage_counts_abandoned(self):
  ep=self.root/'attempts/a/episodes/1';ep.mkdir(parents=True);rec={'episode_id':'1','metrics':{'success':0.,'spl':0.,'oracle_success':1.,'distance_to_goal':4.,'ndtw':.4},'episode_wall_seconds':12,'usage':{}}
  write(ep/'result.json',rec);write(ep/'status.json',{'status':'completed'});write(ep/'api/00001.json',{'response':{'usage':{'input_tokens':10,'output_tokens':2,'total_tokens':12}},'elapsed_seconds':3})
  abandoned=self.root/'attempts/b/episodes/2';abandoned.mkdir(parents=True);(abandoned/'request_journal.jsonl').write_text('{"request_id":2}\n')
  baseline=self.root/'baseline.json';write(baseline,{'1':rec})
  with patch.object(campaign,'EVAL',self.root),patch.object(campaign,'BASELINE',baseline):
   got=campaign.accepted();self.assertEqual(set(got),{'1'});summary=campaign.summarize(got,{'1','2'});self.assertFalse(summary['complete']);self.assertEqual(summary['actual_evaluation_usage']['requests'],2);self.assertEqual(summary['actual_evaluation_usage']['requests_without_usage'],1)
   write(self.root/'attempts/c/episodes/1/result.json',rec);write(self.root/'attempts/c/episodes/1/status.json',{'status':'completed'})
   with self.assertRaises(RuntimeError):campaign.accepted()
 def test_quota_error_is_not_retried_or_frozen(self):
  (self.root/'api.txt').write_text('api_key="sk-testplaceholder"\nbase_url="https://invalid.example/v1"')
  class Response:
   status_code=403;ok=False
   def json(self):return {'error':{'code':'insufficient_user_quota'}}
  build.ABORT.clear()
  with patch.object(build,'ROOT',self.root/'run'),patch.object(build,'PROJECT',self.root),patch('requests.Session.post',return_value=Response()) as post:
   with self.assertRaises(build.FatalError):build.extract((0,self.demos))
   self.assertEqual(post.call_count,1);self.assertFalse((self.root/'run/jobs/00000/result.json').exists());self.assertFalse((self.root/'run/library/manifest.json').exists())
if __name__=='__main__':unittest.main()
