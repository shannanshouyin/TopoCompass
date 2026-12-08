import csv
from .common import ROOT,read,write,aggregate

def export():
 summary=aggregate();records=read(ROOT/'episode_results.json');baseline=read('data/logs/etp_full_val_diagnostics/episode_results.json')
 rows=[]
 for eid,r in records.items():
  row={'episode_id':eid,**r['metrics'],**r['usage'],'episode_wall_seconds':r['episode_wall_seconds']}
  for key in ['success','spl','ndtw','distance_to_goal']:row['etp_'+key]=baseline[eid]['metrics'][key]
  rows.append(row)
 with (ROOT/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 paired={'episodes':len(records),'full_split_complete':summary['complete'],'V0':summary['metrics'],'ETP_same_ids':{k:sum(baseline[eid]['metrics'][k] for eid in records)/len(records) for k in next(iter(baseline.values()))['metrics']}}
 write(ROOT/'comparison_summary.json',paired)
if __name__=='__main__':export()
