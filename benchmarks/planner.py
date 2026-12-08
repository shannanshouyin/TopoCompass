import ast,base64,json,re,time
from pathlib import Path
import requests
from common import PROJECT,write,append,encode
source=ast.parse((PROJECT/'gpt_vln/planner.py').read_text())
CONSTANTS={n.targets[0].id:ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['INSTRUCTIONS','SCHEMA']}
SCHEMA=CONSTANTS['SCHEMA']
def image_content(path):return {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(Path(path).read_bytes()).decode()}
class OperationalError(RuntimeError):pass
class Planner:
 def __init__(self,benchmark,output):
  settings=(PROJECT/'api.txt').read_text();self.key=re.search(r'sk-[A-Za-z0-9_-]+',settings).group();self.base=re.search(r'base_url\s*=\s*"([^"]+)"',settings).group(1).rstrip('/');self.session=requests.Session();self.output=Path(output);self.seq=0
  self.instructions=CONSTANTS['INSTRUCTIONS']
  if benchmark=='ovon':self.instructions+='\nThis is open-vocabulary object-goal navigation. Find any valid instance of the requested category by visual exploration. No route instruction is supplied. Stop only after approaching the target closely. Never infer that a category is absent merely because it is not currently visible.'
  elif benchmark=='hm3d_v2':self.instructions+='\nThis is object-goal navigation. Find any valid instance of the requested category by visual exploration. No route instruction is supplied. Stop only after approaching the target closely. Never infer that a category is absent merely because it is not currently visible.'
  elif benchmark in ('r2r','rxr'):pass
  else:self.instructions=self.instructions.replace('before ending the episode','before declaring the current navigation stage complete');self.instructions+='\nThis is one long-horizon task containing multiple ordered navigation stages. Infer the stage order from the full instruction. A stop action marks completion of exactly ONE navigation stage and then continues to the next stage; do not combine multiple stages into one stop. Grab/release are symbolic task context, not physical arm actions. Use the number of previous stop declarations and your visual memory to track progress. The environment does not tell you whether a stop was correct. Preserve memory between stages.'
  self.usage={'requests':0,'input_tokens':0,'output_tokens':0,'total_tokens':0,'cached_input_tokens':0,'reasoning_tokens':0,'failed_requests':0,'requests_without_usage':0,'api_seconds':0.}
 def validate_decision(self,decision):
  if not isinstance(decision,dict) or set(decision)!=set(['action','node_id']) or decision['action'] not in ['move','stop','inspect'] or not isinstance(decision['node_id'],str):raise OperationalError('Invalid action schema')
 def decide(self,step,messages):
  payload={'model':'gpt-6.2-sol','instructions':self.instructions,'input':messages,'max_output_tokens':2048,'text':{'format':{'type':'json_schema','name':'navigation_action','strict':True,'schema':getattr(self,'schema',SCHEMA)}}}
  failures=0
  while True:
   self.seq+=1;self.usage['requests']+=1;start=time.monotonic();record={'step':step,'request_index':self.seq,'started_unix':time.time(),'model_requested':'gpt-6.2-sol'}
   append(self.output/'request_journal.jsonl',record);retry=False
   try:
    response=self.session.post(self.base+'/responses',headers={'Authorization':'Bearer '+self.key},json=payload,timeout=(15,180));record['http_status']=response.status_code
    try:data=response.json()
    except ValueError:data={}
    if not response.ok:
     record['provider_error']=data.get('error');retry=response.status_code in [408,425,429] or response.status_code>=500
     raise OperationalError('HTTP '+str(response.status_code))
    record['response']=data;u=data.get('usage') or {}
    for k in ['input_tokens','output_tokens','total_tokens']:self.usage[k]+=u.get(k,0)
    self.usage['cached_input_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0);self.usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0)
    if not u:self.usage['requests_without_usage']+=1
    if data.get('model')!='gpt-6.2-sol':raise OperationalError('Model routing mismatch')
    if data.get('status')!='completed':raise OperationalError('Incomplete API response')
    answer=''.join(c.get('text','') for o in data.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text');decision=json.loads(answer)
    self.validate_decision(decision)
    return decision
   except (requests.RequestException,OperationalError,ValueError) as e:
    record['error']=str(e).replace(self.key,'[REDACTED]');self.usage['failed_requests']+=1
    if 'response' not in record:self.usage['requests_without_usage']+=1
    if isinstance(e,requests.RequestException):retry=True
    if not retry:raise OperationalError(record['error'])
    failures+=1
   finally:
    record['elapsed_seconds']=time.monotonic()-start;self.usage['api_seconds']+=record['elapsed_seconds'];write(self.output/'api'/('%05d.json'%self.seq),record);write(self.output/'usage.json',self.usage)
   write(self.output/'network_wait.json',{'step':step,'failures':failures,'retry_seconds':min(300,30*failures)});time.sleep(min(300,30*failures))
