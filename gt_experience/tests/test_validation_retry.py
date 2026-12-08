import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from gt_experience import build

class ValidationRetryTests(unittest.TestCase):
 def test_typo_feedback_preserves_strict_validation_and_completed_resume(self):
  demos=[{'source_id':'rxr_guide/train/1','instruction':'Walk tot he chair on the right facing you.'}]
  rule={'condition':'When the instruction asks for a chair on the right.','action':'Find the specified chair using current visual evidence.','caveat':'Do not stop solely on recognizing a chair.','theme':'goal_confirmation','instruction_quote':'the chair on the right facing you'}
  bad={'entries':[{'source_id':demos[0]['source_id'],'rules':[rule]}]}
  good=copy.deepcopy(bad);good['entries'][0]['rules'][0]['instruction_quote']='chair on the right facing you'
  with self.assertRaises(ValueError):build.validate(bad,demos)
  class Response:
   status_code=200;ok=True
   def __init__(self,answer):self.answer=answer
   def json(self):return {'model':build.MODEL,'status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps(self.answer)}]}],'usage':{'input_tokens':10,'output_tokens':10,'total_tokens':20}}
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'api.txt').write_text('api_key="sk-placeholder"\nbase_url="https://invalid.example/v1"')
   build.ABORT.clear()
   with patch.object(build,'ROOT',root/'run'),patch.object(build,'PROJECT',root),patch('requests.Session.post',side_effect=[Response(bad),Response(good)]) as post,patch('time.sleep'):
    self.assertEqual(build.extract((0,demos)),0)
    self.assertEqual(post.call_count,2)
    second=post.call_args_list[1].kwargs['json']
    self.assertIn('preserving spelling errors',second['input'][1]['content'][0]['text'])
    self.assertIn('rxr_guide/train/1',second['input'][1]['content'][0]['text'])
    result=json.loads((root/'run/jobs/00000/result.json').read_text())
    self.assertEqual(result['answer'],good)
    logs=[json.loads(p.read_text()) for p in (root/'run/jobs/00000/api').glob('*.json')]
    self.assertEqual(sorted(x['status'] for x in logs),['accepted','failed'])
    self.assertTrue(any('validation_retry_feedback' in x for x in logs))
    build.extract((0,demos));self.assertEqual(post.call_count,2)
  build.ABORT.clear()

if __name__=='__main__':unittest.main()
