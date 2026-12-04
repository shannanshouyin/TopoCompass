"""Run matching baseline/GPT shards and combine all 20 paired episodes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .backend import write_json


def run_group(mode,root,subsets,gpus,model):
    directory=root/('baseline' if mode=='baseline' else 'gpt62')
    directory.mkdir(parents=True,exist_ok=True)
    processes=[]
    started=time.monotonic()
    environment=dict(os.environ,GLOG_minloglevel='2',MAGNUM_LOG='quiet',TF_CPP_MIN_LOG_LEVEL='3',PYTHONUNBUFFERED='1')
    for index,subset in enumerate(subsets):
        output=directory/('shard%d'%index)
        log=(directory/('shard%d.log'%index)).open('w')
        command=[sys.executable,'-m','gpt_vln.runner','--mode',mode,'--model',model,
                 '--gpu',str(gpus[index%len(gpus)]),'--subset',str(subset),'--output',str(output)]
        processes.append((subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment),log,output))
    codes=[]
    for process,log,output in processes:
        codes.append(process.wait());log.close()
    elapsed=time.monotonic()-started
    write_json(directory/'process_status.json',{'exit_codes':codes,'wall_seconds':elapsed})
    if any(codes):
        raise RuntimeError('Shard failed, see '+str(directory))
    records={}; usage={}; failures=[]
    (directory/'episodes').mkdir(exist_ok=True)
    for _,_,output in processes:
        shard=json.loads((output/'episode_results.json').read_text())
        assert not set(records).intersection(shard),'Duplicate episode'
        records.update(shard)
        summary=json.loads((output/'summary.json').read_text())
        failures.extend(summary['failed_episode_ids'])
        for key,value in summary['usage'].items(): usage[key]=usage.get(key,0)+value
        for episode_id in shard:
            (directory/'episodes'/episode_id).symlink_to((output/'episodes'/episode_id).resolve(),target_is_directory=True)
    expected={episode['episode_id'] for p in subsets for episode in json.loads(p.read_text())['episodes']}
    assert set(records)==expected
    metrics={key:sum(row['metrics'][key] for row in records.values())/len(records)
             for key in next(iter(records.values()))['metrics']}
    summary={'episodes':len(records),'failed_episode_ids':failures,'metrics':metrics,
             'total_wall_seconds':elapsed,'episode_wall_seconds':sum(row['episode_wall_seconds'] for row in records.values()),
             'usage':usage,'workers':len(subsets),'gpus':gpus}
    write_json(directory/'episode_results.json',records)
    write_json(directory/'summary.json',summary)
    write_json(directory/'api_usage.json',usage)
    print('GROUP_COMPLETE',mode,json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--gpus',type=int,nargs='+',default=[1,2]);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--model',default='gpt-6.2-sol');args=parser.parse_args()
    root=Path(args.root).resolve();root.mkdir(parents=True,exist_ok=True)
    source=json.loads(Path('gpt_vln/subset20.json').read_text())
    subsets=[]
    for index in range(args.workers):
        part=dict(source,episodes=source['episodes'][index::args.workers])
        path=root/('subset_shard%d.json'%index);write_json(path,part);subsets.append(path)
    write_json(root/'benchmark_config.json',{'workers':args.workers,'gpus':args.gpus,'model':args.model,
        'subset':source,'order':['baseline','gpt'],'reason':'bounded concurrent API requests; matching execution schedule'})
    run_group('baseline',root,subsets,args.gpus,args.model)
    run_group('gpt',root,subsets,args.gpus,args.model)

if __name__=='__main__': main()
