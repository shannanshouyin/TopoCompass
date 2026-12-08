import random,shutil,math
from pathlib import Path
from .common import ROOT,read,write,sha

def main():
 if ROOT.exists():raise RuntimeError('Plan already exists; resume the coordinator, do not regenerate batches')
 historical=Path('data/logs/gpt_vln_comparison_parallel/gpt62').resolve();old=read(historical/'episode_results.json');assert len(old)==20
 provenance=read(historical.parent/'provenance.json');assert all(sha(p)==h for p,h in provenance['source_hashes'].items())
 assert sha(provenance['checkpoint'])==provenance['checkpoint_sha256']
 full=read('work/full_val/all1839.json');assert len(full['episodes'])==1839
 assert sha('data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz')==full['dataset_sha256']
 for eid in old:assert read(historical/'episodes'/eid/'status.json')['status']=='completed'
 rng=random.Random(20261204);groups={}
 for e in full['episodes']:
  if e['episode_id'] not in old:groups.setdefault(e['scene_id'],[]).append(e)
 for k in sorted(groups):rng.shuffle(groups[k])
 ROOT.mkdir();(ROOT/'reused').mkdir();(ROOT/'attempts').mkdir()
 for name in ['episode_results.json','summary.json']:shutil.copy2(str(historical/name),str(ROOT/'reused'/name))
 batches=[]
 while sum(map(len,groups.values())):
  n=sum(map(len,groups.values()));size=min(100,n);raw={k:len(v)*size/n for k,v in groups.items()};allocation={k:int(v) for k,v in raw.items()}
  for k in sorted(groups,key=lambda k:(-(raw[k]-allocation[k]),k))[:size-sum(allocation.values())]:allocation[k]+=1
  eps=[]
  for k in sorted(groups):eps+=groups[k][:allocation[k]];del groups[k][:allocation[k]]
  rng.shuffle(eps);name='batch_%02d'%(len(batches)+1);manifest=dict(full,episodes=eps,selection='fixed scene-stratified batches excluding historical20',batch=name)
  write(ROOT/'batches'/(name+'.json'),manifest);batches.append({'name':name,'size':len(eps),'manifest':str(ROOT/'batches'/(name+'.json'))})
 ids=[e['episode_id'] for b in batches for e in read(b['manifest'])['episodes']];assert len(ids)==1819 and len(set(ids))==1819 and not set(ids)&set(old)
 write(ROOT/'plan.json',{'episodes':full['episodes'],'dataset_sha256':full['dataset_sha256'],'historical_root':str(historical),'historical_ids':sorted(old),'model':'gpt-6.2-sol','batch_seed':20261204,'batches':batches,'workers':4,'navigation_seed':100,'checkpoint':provenance['checkpoint'],'checkpoint_sha256':provenance['checkpoint_sha256'],'source_hashes':provenance['source_hashes'],'execution_layer_hashes':{str(p):sha(p) for p in Path('v0_full').glob('*.py')}})
 print('Prepared',len(batches),'batches:',[b['size'] for b in batches])
if __name__=='__main__':main()
