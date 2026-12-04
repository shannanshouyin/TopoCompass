"""Produce paired metrics and token/time accounting from completed comparison runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from .backend import write_json


def summarize(root, destination):
    root=Path(root); destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    subset=json.loads(Path('gpt_vln/subset20.json').read_text())
    ids={item['episode_id'] for item in subset['episodes']}
    scenes={item['episode_id']:item['scene_id'] for item in subset['episodes']}
    summaries={}
    rows=[]
    for label,directory in [('ETP-R1','baseline'),('GPT-6.2-Sol','gpt62')]:
        run=root/directory
        results=json.loads((run/'episode_results.json').read_text())
        assert set(results)==ids,'Incomplete episode coverage for '+label
        summary=json.loads((run/'summary.json').read_text())
        assert summary['episodes']==20
        summaries[label]=summary
        for episode_id,result in results.items():
            metric=result['metrics']; usage=result['usage']
            episode_dir=run/'episodes'/episode_id
            actions=[json.loads(line) for line in (episode_dir/'actions.jsonl').read_text().splitlines()]
            decisions=episode_dir/'decisions.jsonl'
            inspections=sum(json.loads(line)['decision']['action']=='inspect' for line in decisions.read_text().splitlines()) if decisions.exists() else 0
            row={'agent':label,'episode_id':episode_id,'scene_id':scenes[episode_id],
                 'success':metric['success'],'spl':metric['spl'],'ne_m':metric['distance_to_goal'],
                 'ndtw':metric['ndtw'],'sdtw':metric['sdtw'],'oracle_success':metric['oracle_success'],
                 'path_length_m':metric['path_length'],'low_level_steps':sum(a['feedback']['low_level_steps'] for a in actions),
                 'high_level_actions':len(actions),'inspect_calls':inspections,
                 'wall_seconds':result['episode_wall_seconds'],'api_seconds':usage.get('api_seconds',0),
                 'api_requests':usage.get('requests',0),'input_tokens':usage.get('input_tokens',0),
                 'output_tokens':usage.get('output_tokens',0),'cached_input_tokens':usage.get('cached_input_tokens',0),
                 'reasoning_tokens':usage.get('reasoning_tokens',0),'total_tokens':usage.get('total_tokens',0),
                 'failed_requests':usage.get('failed_requests',0),
                 'requests_without_usage':usage.get('requests_without_usage',0),
                 'operational_failure':(episode_dir/'failure.json').exists()}
            rows.append(row)
    with (destination/'episode_comparison.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    baseline=summaries['ETP-R1']['metrics']; gpt=summaries['GPT-6.2-Sol']['metrics']
    report={'subset':subset,'results':summaries,
        'gpt_minus_baseline':{key:gpt[key]-baseline[key] for key in ('success','spl','distance_to_goal','ndtw','sdtw')},
        'protocol':{'dataset':'R2R-CE val_unseen','episodes':20,'subset_seed':20261202,'navigation_seed':100,
            'high_level_budget':15,'back_algo':'control','allow_sliding':True,
            'parallelism_per_agent':'four workers, each one environment; two shared GPUs',
            'baseline':'unmodified RLTrainer.rollout with telemetry-only environment subclass',
            'gpt':'GPT semantic decisions; original waypoint/panorama computations retained as backend compatibility',
            'model_change':'User approved gpt-6.2-sol after requested gpt-6-astra returned gpt-6.1-sol',
            'timing':'total includes initialization; episode sum includes reset, decision, movement and logging',
            'token_accounting':'reported API usage for all attempts, including retries; cached and reasoning are subcategories',
            'hardware_note':'shared RTX 4090 server; both agents use GPUs 1 and 2, two workers per GPU'},
        'artifacts_root':str(root.resolve())}
    preliminary=root/'preliminary_usage.json'
    report['preliminary_run_usage']=json.loads(preliminary.read_text()) if preliminary.exists() else {}
    report['total_reported_tokens_including_preliminary']=summaries['GPT-6.2-Sol']['usage']['total_tokens']+sum(v.get('total_tokens',0) for v in report['preliminary_run_usage'].values())
    write_json(destination/'comparison_summary.json',report)
    write_json(destination/'subset20.json',subset)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='data/logs/gpt_vln_comparison')
    parser.add_argument('--output',required=True);args=parser.parse_args()
    print(json.dumps(summarize(args.root,args.output),indent=2))
