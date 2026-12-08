import json,hashlib,os,time
from pathlib import Path
ROOT=Path('data/logs/v0_full_val_unseen').resolve()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False));tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def live(pid,output):
 try:return str(output).encode() in Path('/proc/%d/cmdline'%pid).read_bytes()
 except OSError:return False
def classify(record):
 code=record.get('http_status')
 if code in [408,425,429] or (code is not None and code>=500):return 'transient'
 if code is None:return 'transient'
 return 'permanent'
def accepted(root=ROOT):
 records=read(root/'reused/episode_results.json');sources={eid:str(Path(read(root/'plan.json')['historical_root'])/'episodes'/eid) for eid in records}
 for p in sorted((root/'attempts').glob('*/worker*/episodes/*/result.json')):
  directory=p.parent;status=directory/'status.json'
  if not status.exists() or read(status).get('status')!='completed' or (directory/'failure.json').exists():continue
  record=read(p);eid=str(record['episode_id'])
  if eid in records:raise RuntimeError('Duplicate completed episode: '+eid)
  records[eid]=record;sources[eid]=str(directory)
 return records,sources
def aggregate(root=ROOT):
 records,sources=accepted(root);plan=read(root/'plan.json');expected={e['episode_id'] for e in plan['episodes']};assert set(records)<=expected
 usage={};unknown_inflight=0;attempts=0;worker_seconds=0.
 for p in (root/'attempts').glob('*/worker*/api_usage.json'):
  for k,v in read(p).items():usage[k]=usage.get(k,0)+v
 for ep in (root/'attempts').glob('*/worker*/episodes/*'):
  if not ep.is_dir():continue
  journal=ep/'request_journal.jsonl'
  if journal.exists():
   for line in journal.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not (ep/'api'/('%05d.json'%r['request_id'])).exists():unknown_inflight+=1
 for p in (root/'attempts').glob('*/worker*/worker_exit.json'):
  attempts+=1;worker_seconds+=read(p).get('wall_seconds',0)
 complete=set(records)==expected
 if complete:
  # Final truth comes from durable request records, including abandoned attempts.
  usage={'requests':unknown_inflight,'input_tokens':0,'output_tokens':0,'total_tokens':0,'cached_input_tokens':0,'reasoning_tokens':0,'api_seconds':0.,'failed_requests':0,'requests_without_usage':unknown_inflight}
  for p in (root/'attempts').glob('*/worker*/episodes/*/api/*.json'):
   record=read(p);u=record.get('response',{}).get('usage') or {};usage['requests']+=1
   for k in ['input_tokens','output_tokens','total_tokens']:usage[k]+=u.get(k,0)
   usage['cached_input_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0);usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0)
   usage['api_seconds']+=record.get('elapsed_seconds',0);usage['failed_requests']+=int('error' in record);usage['requests_without_usage']+=int(not u)
 sessions=[read(p) for p in (root/'sessions').glob('*.json')]
 active_seconds=sum(r.get('wall_seconds',time.time()-r['started_unix']) for r in sessions)
 total_usage=dict(read(root/'reused/summary.json')['usage'])
 for k,v in usage.items():total_usage[k]=total_usage.get(k,0)+v
 completed_new={eid:r for eid,r in records.items() if eid not in read(root/'reused/episode_results.json')}
 accepted_usage={}
 for r in completed_new.values():
  for k,v in r['usage'].items():accepted_usage[k]=accepted_usage.get(k,0)+v
 overhead={k:v-accepted_usage.get(k,0) for k,v in usage.items()}
 result={'episodes':len(records),'expected_episodes':len(expected),'reused_episodes':20,'new_completed_episodes':len(completed_new),'complete':set(records)==expected,
 'metrics':{k:sum(r['metrics'][k] for r in records.values())/len(records) for k in next(iter(records.values()))['metrics']},
 'usage_including_historical':total_usage,'new_actual_usage':usage,'new_accepted_episode_usage':accepted_usage,'unfinished_or_abandoned_attempt_usage':overhead,
 'usage_reconciled_from_raw_request_logs':complete,'active_coordinator_wall_seconds':active_seconds,'elapsed_since_first_session_seconds':time.time()-min((r['started_unix'] for r in sessions),default=time.time()),'requests_without_finished_local_record':unknown_inflight,'finished_worker_attempts':attempts,'sum_finished_worker_wall_seconds':worker_seconds,
 'new_completed_episode_wall_seconds':sum(r['episode_wall_seconds'] for r in completed_new.values()),
 'note':'Missing local response records can include unreported provider usage. Active and discarded attempts count toward actual usage; cached/reasoning tokens are subcategories.'}
 write(root/'episode_results.json',records);write(root/'episode_sources.json',sources);write(root/'summary.json',result)
 return result
