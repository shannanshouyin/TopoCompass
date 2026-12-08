"""Shared bounded inspect/recall loop; simulator-independent."""
import json
import numpy as np
from common import write,append
from planner import image_content,OperationalError
from experience import valid_recall

def choose(planner,memory,snapshot,panorama,step):
 paths=[str(panorama)];messages=[{'role':'user','content':[{'type':'input_text','text':json.dumps(snapshot,default=lambda v:np.asarray(v).tolist())},image_content(panorama)]}];inspections=0;corrections=0;recalls=0
 while True:
  write(memory.root/('context_%03d_%d_%d_%d.json'%(step,inspections,corrections,recalls)),{'snapshot':snapshot,'image_paths':paths,'inspect_count':inspections,'recall_count':recalls})
  decision=planner.decide(step,messages);action,target=decision['action'],decision['node_id'];legal={'move':snapshot['legal_move_ids'],'stop':snapshot['legal_stop_ids'],'inspect':snapshot['legal_inspect_ids'] if inspections<2 else []}
  messages.append({'role':'assistant','content':[{'type':'output_text','text':json.dumps(decision)}]})
  if action=='recall' and getattr(planner,'mode','off')=='on_demand' and recalls<2 and valid_recall(decision):
   recalls+=1;append(memory.root/'decisions.jsonl',{'step':step,'decision':decision})
   result=planner.experience.query(decision['memory_request'],step)
   result['remaining_recalls']=2-recalls
   messages.append({'role':'user','content':[{'type':'input_text','text':json.dumps(result)}]});continue
  if target not in legal.get(action,[]):
   if corrections>=1:raise OperationalError('Repeated illegal action target')
   corrections+=1;messages.append({'role':'user','content':[{'type':'input_text','text':'Invalid action. Choose a legal target: '+json.dumps(legal)+'; remaining memory recalls: '+str(2-recalls)}]});continue
  append(memory.root/'decisions.jsonl',{'step':step,'decision':decision})
  if action!='inspect':return decision
  inspections+=1;record,images=memory.inspect(target);paths.extend(images);messages.append({'role':'user','content':[{'type':'input_text','text':json.dumps({'inspected_node':record,'remaining_inspections':2-inspections},default=lambda v:np.asarray(v).tolist())}]+[image_content(p) for p in images]})

