"""Keep V0 rollout/control intact; augment only the request with retrieved rules."""
import copy,json
from .common import ROOT,write
from .retrieval import Library,GUIDANCE
from v0_full import worker as durable

def main():
 durable.ROOT=ROOT/'evaluation'
 class ExperiencePlanner(durable.ResilientPlanner):
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw);self.library=Library();self.retrieval_cache={};write(self.output/'experience_manifest.json',self.library.manifest)
  def decide(self,episode_id,step,messages):
   if episode_id not in self.retrieval_cache:
    snapshot=json.loads(messages[0]['content'][0]['text']);self.retrieval_cache[episode_id]=self.library.search(snapshot['instruction'])
   rules=self.retrieval_cache[episode_id];extended=copy.deepcopy(messages)
   extended[0]['content'].append({'type':'input_text','text':GUIDANCE+'\n'+json.dumps({'retrieved_training_experience':rules},ensure_ascii=False)})
   write(self.output/'episodes'/str(episode_id)/'retrieved_experience.json',{'rules':rules,'library_sha256':self.library.manifest['sqlite_sha256'],'retrieval':'instruction-only FTS5 BM25, top3 distinct training routes; no validation GT'})
   return super().decide(episode_id,step,extended)
 durable.ResilientPlanner=ExperiencePlanner;durable.main()
if __name__=='__main__':main()
